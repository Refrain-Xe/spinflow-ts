#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_vram.py -- gpu4pyscf 杂化泛函 DF-JK OOM 单体系显存遥测探针 (Colab A100 / GPU4PySCF).

背景: Phase 0 A100-40G wB97X-D/def2-TZVP 批次在 nao>=1205/1226 起 CUDARuntimeError OOM
且仅 sample 级捕获、无阶段定位; 批次后段更小 nao 也爆 (池碎片化/顺序效应嫌疑)。
本探针在真实 Colab 会话上、单体系、逐阶段打点 cupy 池 (used_bytes/total_bytes/n_free_blocks)
与设备层显存 (nvidia-smi used + memGetInfo 采样线程峰值), OOM 时自动输出"最后完成阶段/
失败阶段/最后 SCF cycle"级定位, 并对已安装的 gpu4pyscf 源码做 blksize/max_memory/omega
分块逻辑取证 (grep 关键函数与默认值, 存 /content/work/probe/gpu4pyscf_jk_source.txt)。

红线:
- 只读输入, 探针只写 --out-dir (默认 /content/work/probe/), 绝不碰 /content/work 其它文件;
- 脚本内所有数字均为运行期实测, 零预测值 (与 Phase 0 gate/README 口径一致);
- 严禁 ssh, 严禁本地 QM; 本脚本只在 Colab GPU 会话上由 Coordinator 经 stdin+runpy 执行。

旋钮 (--knob, 每个模式独立子进程隔离污染, 由 --knob-suite 驱动):
  none              基线 (干净池, 默认构建路径 1:1 复刻 _build_gpu_mf)
  max_memory:<MB>   设 mf.max_memory (construction 前设于 CPU mf 与 mol, to_gpu 后重设
                    mf 与 with_df.max_memory), 验证 gpu4pyscf DF 分块是否真的尊重该值
  pool_disable      cp.cuda.set_allocator(None) 分配器直通 (禁池化), 测碎片化影响;
                    直通模式下 cupy 池统计归零, 判读只依赖 nvidia-smi/memGetInfo/采样峰值
  desc_order        进程内"降序分配梯子"预污染 cupy 池: 按 --desc-ladder 降序 alloc 一串
                    大块、随后全部引用释放 + free_all_blocks (不留活块、只留碎片化自由块),
                    复现批次后段"池被前序 sample 碎片化"的顺序效应; 对照基线峰值/OOM 差异
                    (语义约定 2026-11-26, 已在 hub 向 Coordinator 声明; 批次层"样本按 nao
                    降序调度"建议只写 README, 不在本探针内行使)

退出码: 0 成功; 2 OOM(自动阶段定位); 3 nao-guard 拦截; 4 其它失败; 5 环境不可用。
suite 父进程恒 0 (各模式 returncode 记入 suite summary)。
"""
import argparse
import glob
import importlib.util
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback

SCHEMA = "probe_vram_v1"
DEFAULT_OUT_DIR = "/content/work/probe"
DEFAULT_DATA_ROOT = "/content/work/data/ROST61/rost61"
DEFAULT_LADDER_MB = "8192,4096,2048,1024,512,256"
SUITE_DEFAULT = "none,max_memory:20000,pool_disable,desc_order"
# 运行策略阈值(非物理预测): 已知成功带 nao<=1216 与已知 OOM 带 nao>=1226 之间取 1500,
# 超过即拒绝在本次会话继续 DF/JK/SCF (--nao-max 可显式放宽, 例如 80G 卡)。
DEFAULT_NAO_MAX = 1500
TICK_EVERY_CYCLE = 10


# ---------------------------------------------------------------- utilities
def _gb(x):
    try:
        return "%.2fGB" % (float(x) / (1024 ** 3))
    except Exception:
        return "n/a"


def _safe_jsonable(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_safe_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe_jsonable(x) for k, x in v.items()}
    return str(v)


def nvidia_smi_used_total():
    """设备层显存 (driver 视角, 含池外占用)。失败返回 (None, None) 走 memGetInfo 回退。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            first = out.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            return int(parts[0]) * 1024 * 1024, int(parts[1]) * 1024 * 1024
    except Exception:
        pass
    return None, None


def gpu_name():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "unknown"


def is_oom_exception(exc):
    name = type(exc).__name__
    msg = str(exc)
    return ("CUDARuntimeError" in name or "OutOfMemory" in name or "MemoryError" in name
            or "out of memory" in msg.lower() or "cudaErrorMemoryAllocation" in msg)


# ---------------------------------------------------------------- telemetry
class VRAMTelemetry:
    """逐阶段 cupy 池 + 设备显存打点; 后台采样线程追设备峰值 (捕捉池外瞬态)。"""

    def __init__(self, cp, out_jsonl, tag, knob):
        self.cp = cp
        self.tag = tag
        self.knob = knob
        self.t0 = time.perf_counter()
        self.records = []
        self.peak_device_used = 0
        self.peak_pool_used = 0
        self.sampler_stop = threading.Event()
        self.sampler_err = None
        self._thr = threading.Thread(target=self._sampler_loop, daemon=True)
        self._thr.start()
        self.out_jsonl = out_jsonl
        os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)

    # -- 采样线程只读 memGetInfo(廉价), 抓 nvidia-smi 打点间隔内的瞬态峰值
    def _sampler_loop(self):
        while not self.sampler_stop.is_set():
            try:
                free, total = self.cp.cuda.runtime.memGetInfo()
                used = total - free
                if used > self.peak_device_used:
                    self.peak_device_used = used
                pu = self.cp.get_default_memory_pool().used_bytes()
                if pu > self.peak_pool_used:
                    self.peak_pool_used = pu
            except Exception as e:  # 采样线程异常绝不带崩探针
                self.sampler_err = repr(e)
                return
            self.sampler_stop.wait(0.5)

    def snapshot(self):
        pool = self.cp.get_default_memory_pool()
        rec = {
            "t_s": round(time.perf_counter() - self.t0, 3),
            "pool_used": int(pool.used_bytes()),
            "pool_total": int(pool.total_bytes()),  # 池保留(含已 free 未归还块)
            "n_free_blocks": int(pool.n_free_blocks()),
        }
        smi_used, smi_total = nvidia_smi_used_total()
        if smi_used is None:
            try:
                free, total = self.cp.cuda.runtime.memGetInfo()
                smi_used, smi_total = total - free, total
                rec["device_src"] = "memGetInfo"
            except Exception:
                smi_used, smi_total = None, None
        else:
            rec["device_src"] = "nvidia-smi"
        if smi_used is not None:
            rec["device_used"] = int(smi_used)
            rec["device_total"] = int(smi_total)
        if rec["pool_used"] > self.peak_pool_used:
            self.peak_pool_used = rec["pool_used"]  # 打点同步更新池峰值(补采样线程间隔)
        rec["peak_device_used"] = int(self.peak_device_used)
        rec["peak_pool_used"] = int(self.peak_pool_used)
        if "device_used" in rec and rec["device_used"] > rec["peak_device_used"]:
            rec["peak_device_used"] = rec["device_used"]  # 打点同步更新峰值(补采样线程间隔)
            self.peak_device_used = rec["device_used"]
        if self.records:
            rec["delta_pool_used_vs_prev"] = rec["pool_used"] - self.records[-1]["pool_used"]
            prev = self.records[-1]
            if "device_used" in rec and "device_used" in prev:
                rec["delta_device_used_vs_prev"] = rec["device_used"] - prev["device_used"]
        return rec

    def tick(self, stage, **extra):
        rec = {"stage": stage, "knob": self.knob}
        rec.update(self.snapshot())
        rec.update({k: _safe_jsonable(v) for k, v in extra.items()})
        self.records.append(rec)
        with open(self.out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        bits = ["t=%.1fs" % rec["t_s"], "stage=%s" % stage,
                "pool_used=%s" % _gb(rec["pool_used"]),
                "pool_total=%s" % _gb(rec["pool_total"]),
                "free_blocks=%d" % rec["n_free_blocks"]]
        if "device_used" in rec:
            bits += ["smi_used=%s" % _gb(rec["device_used"]),
                     "peak=%s" % _gb(rec["peak_device_used"])]
        for k, v in extra.items():
            if isinstance(v, (int, float, str, bool)):
                bits.append("%s=%s" % (k, v))
            elif isinstance(v, (tuple, list)) and len(v) <= 4:
                bits.append("%s=%s" % (k, v))
        print("[probe] " + " ".join(bits), flush=True)
        return rec

    def close(self):
        self.sampler_stop.set()
        try:
            self._thr.join(timeout=3)
        except Exception:
            pass

    def oom_report(self, last_ok_stage, fail_stage, exc):
        pool = self.cp.get_default_memory_pool()
        try:
            free, total = self.cp.cuda.runtime.memGetInfo()
        except Exception:
            free, total = None, None
        rep = {
            "oom": True,
            "oom_exception_class": type(exc).__name__,
            "oom_message": str(exc)[:500],
            "last_completed_stage": last_ok_stage,
            "failing_stage": fail_stage,
            "pool_used": int(pool.used_bytes()),
            "pool_total": int(pool.total_bytes()),
            "n_free_blocks": int(pool.n_free_blocks()),
            "peak_device_used": int(self.peak_device_used),
            "peak_pool_used": int(self.peak_pool_used),
            "sampler_error": self.sampler_err,
        }
        if free is not None:
            rep["device_free_at_oom"] = int(free)
            rep["device_total"] = int(total)
        return rep


# ---------------------------------------------------------------- forensics
FORENSIC_KEYWORDS = [
    "blksize", "max_memory", "MIN_BLK_SIZE", "ALIGNED", "mem_fraction",
    "omega", "range_coulomb", "_rsh_df", "get_avail_mem", "free_all_blocks",
    "set_allocator", "_cderi",
]
FORENSIC_FUNCS = {
    "df/df.py": ["get_blksize", "loop", "range_coulomb", "build"],
    "df/df_jk.py": ["density_fit", "get_j", "get_k", "get_jk", "get_veff"],
    "lib/cupy_helper.py": ["get_avail_mem"],
    "scf/hf.py": ["kernel"],
}
MAX_FUNC_LINES = 160
MAX_KEYWORD_LINES = 60


def _find_pkg_dir():
    spec = importlib.util.find_spec("gpu4pyscf")
    if spec is not None:
        if getattr(spec, "submodule_search_locations", None):
            return list(spec.submodule_search_locations)[0]
        if getattr(spec, "origin", None):
            return os.path.dirname(spec.origin)
    mod = sys.modules.get("gpu4pyscf")
    if mod is not None and getattr(mod, "__file__", None):
        return os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))
    return None


def _extract_func(lines, func_name):
    """按 def..下一个同缩进顶级语句切函数体, 附行号; 超长截断标记。找不到返回 None。"""
    pat = re.compile(r"^(\s*)def\s+" + re.escape(func_name) + r"\s*\(")
    for i, ln in enumerate(lines):
        m = pat.match(ln)
        if not m:
            continue
        indent = m.group(1)
        out = []
        for j in range(i, len(lines)):
            s = lines[j]
            if j > i and s.strip():
                cur = len(s) - len(s.lstrip())
                top_level = cur <= len(indent) and (
                    s.lstrip().startswith(("@", "def ", "class ")) or not s[0].isspace())
                if top_level:
                    break
            out.append("%5d| %s" % (j + 1, s.rstrip()))
            if len(out) >= MAX_FUNC_LINES:
                out.append("  ... [truncated at %d lines]" % MAX_FUNC_LINES)
                break
        return "\n".join(out)
    return None


def forensic_dump(out_dir, stdout_head=True):
    """grep 已安装 gpu4pyscf 源码: blksize/max_memory/omega 分块逻辑 -> gpu4pyscf_jk_source.txt"""
    path_out = os.path.join(out_dir, "gpu4pyscf_jk_source.txt")
    chunks = []
    chunks.append("# gpu4pyscf DF-JK 显存取证 (运行时对已安装源码 grep; 以 Colab 实装版本为准)")
    chunks.append("# schema=%s time=%s host=%s" % (
        SCHEMA, time.strftime("%Y-%m-%dT%H:%M:%S"), platform.node()))
    pkg_dir = _find_pkg_dir()
    chunks.append("gpu4pyscf_pkg_dir: %s" % pkg_dir)
    try:
        pr = subprocess.run(shlex.split("pip show -f gpu4pyscf"),
                            capture_output=True, text=True, timeout=60)
        pip_txt = (pr.stdout or "") + (("\n[stderr] " + pr.stderr) if (pr.stderr or "").strip() else "")
    except Exception as e:
        pip_txt = "[pip show failed] %r" % (e,)
    chunks.append("\n===== pip show -f gpu4pyscf =====\n" + pip_txt)

    key_stdout = []
    if pkg_dir and os.path.isdir(pkg_dir):
        for rel, funcs in FORENSIC_FUNCS.items():
            path = os.path.join(pkg_dir, rel)
            if not os.path.exists(path):
                alts = glob.glob(os.path.join(pkg_dir, os.path.dirname(rel), "*.py"))
                chunks.append("\n[missing] %s (dir contents: %s)" % (
                    rel, ", ".join(os.path.basename(a) for a in alts) or "none"))
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
            chunks.append("\n" + "=" * 72 + "\n== %s (%d lines)\n" % (rel, len(lines)))
            for fn in funcs:
                body = _extract_func(lines, fn)
                if body:
                    chunks.append("\n--- def %s ---\n%s" % (fn, body))
                    if stdout_head and fn in ("get_blksize", "range_coulomb", "density_fit", "get_avail_mem"):
                        key_stdout.append("--- %s :: def %s ---\n%s" % (rel, fn, body))
                else:
                    chunks.append("\n--- def %s --- [not found in %s]" % (fn, rel))
            chunks.append("\n--- keyword hits (%s) ---" % rel)
            kw_hits = 0
            for i, ln in enumerate(lines):
                if any(re.search(r"\b%s\b" % re.escape(k), ln) for k in FORENSIC_KEYWORDS):
                    chunks.append("%5d| %s" % (i + 1, ln.rstrip()))
                    kw_hits += 1
                    if kw_hits >= MAX_KEYWORD_LINES:
                        chunks.append("  ... [truncated at %d hits]" % MAX_KEYWORD_LINES)
                        break
        chunks.append("\n===== quick constants grep =====")
        for rel in FORENSIC_FUNCS:
            path = os.path.join(pkg_dir, rel)
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for i, ln in enumerate(f.read().splitlines()):
                    if re.match(r"^\s*(MIN_BLK_SIZE|ALIGNED)\s*=", ln) \
                            or re.search(r"mem_fraction\s*=\s*[0-9.]", ln) \
                            or re.search(r"blksize\s*=\s*(min|word_avail)", ln):
                        chunks.append("%s:%5d| %s" % (rel, i + 1, ln.rstrip()))
    else:
        chunks.append("\n[forensics] gpu4pyscf package not importable; only pip show captured.")
    text = "\n".join(chunks)
    os.makedirs(out_dir, exist_ok=True)
    with open(path_out, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if stdout_head and key_stdout:
        print("[probe][forensics] key functions extracted -> %s" % path_out, flush=True)
        for k in key_stdout:
            print("[probe][forensics] " + k.replace("\n", "\n[probe][forensics] ")[:4000], flush=True)
    return {"path": path_out, "pkg_dir": pkg_dir, "bytes": len(text)}


# ---------------------------------------------------------------- knobs
def knob_pool_disable(cp, tm):
    cp.cuda.set_allocator(None)  # 分配器直通: 禁池化, del 即还 driver
    tm.tick("knob_pool_disable",
            note="cupy allocator passthrough; cupy pool stats become no-op, "
                 "judge by nvidia-smi/memGetInfo/sampler peak only")


def knob_desc_order(cp, tm, ladder_mb):
    """降序分配梯子预污染: 降序 alloc 全部块 -> 释放全部引用 + free_all_blocks
    (不留活块、容量近似还原, 只留下碎片化自由块), 复现批次后段的池顺序效应。"""
    tm.tick("desc_order_before", note="pool state before ladder")
    blocks = []
    for mb in ladder_mb:  # 输入必须已降序
        nbytes = int(mb) * 1024 * 1024
        try:
            blocks.append((mb, cp.empty(nbytes // 8, dtype=cp.float64)))
        except Exception as e:
            tm.tick("desc_order_alloc_fail", mb=int(mb), err=repr(e)[:200])
    tm.tick("desc_order_allocated", n_blocks=len(blocks),
            ladder_mb=[int(b[0]) for b in blocks])
    if tm.records:
        tm.records[-1]["pool_total_after_alloc"] = tm.records[-1]["pool_total"]
    del blocks  # 释放全部引用
    cp.get_default_memory_pool().free_all_blocks()
    tm.tick("desc_order_after_free",
            note="free_all_blocks done; fragmentation == leftover n_free_blocks with "
                 "pool_total>>pool_used")


# ---------------------------------------------------------------- molecule / mf
def read_xyz(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().strip().splitlines()
    nat = int(lines[0].strip())
    atom = []
    for ln in lines[2:2 + nat]:
        parts = ln.split()
        atom.append((parts[0], (float(parts[1]), float(parts[2]), float(parts[3]))))
    return atom, nat


def resolve_mol_spec(args):
    """返回 (atom list, charge, spin, source_desc); 只读输入文件。"""
    if args.xyz:
        atom, nat = read_xyz(args.xyz)
        return atom, args.charge, args.spin, "xyz:%s" % args.xyz
    name = args.mol
    if not re.match(r"^m\d+$", name):
        raise SystemExit("--mol 只支持 ROST61 目录名 (m\\d+), 如 m54; 其它体系请用 --xyz <path>")
    d = os.path.join(args.data_root, name)
    xyz = os.path.join(d, "mol.xyz")
    if not os.path.exists(xyz):
        raise SystemExit("preset mol not found: %s (mol.xyz missing)" % xyz)
    atom, nat = read_xyz(xyz)
    chrg_p, uhf_p = os.path.join(d, ".CHRG"), os.path.join(d, ".UHF")
    chrg = int(open(chrg_p).read().strip()) if os.path.exists(chrg_p) else 0
    spin = int(open(uhf_p).read().strip()) if os.path.exists(uhf_p) else 0
    return atom, chrg, spin, "rost61:%s" % d


def build_mf(mol, args, is_uks):
    from gpu4pyscf import dft  # 与 _build_gpu_mf 同路径
    knob, knob_val = parse_knob(args.knob)
    xc = args.xc
    mf_cpu = (dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc))
    if knob == "max_memory":
        mb = int(knob_val)
        mol.max_memory = mb        # gpu4pyscf DF 构造取 mol.max_memory
        mf_cpu.max_memory = mb     # density_fit 构造时拷到 with_df.max_memory
    mf_cpu = mf_cpu.density_fit(auxbasis=args.aux)  # 1:1 复刻 _build_gpu_mf
    mf = mf_cpu.to_gpu()
    mf.grids.level = args.grid_level
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    mf.verbose = 0
    if knob == "max_memory":  # to_gpu 后防御性重设 (保证对象链上均携带)
        mf.max_memory = int(knob_val)
        try:
            mf.with_df.max_memory = int(knob_val)
        except Exception:
            pass
    return mf


def parse_knob(s):
    if not s or s == "none":
        return ("none", None)
    if ":" in s:
        k, v = s.split(":", 1)
        return (k.strip(), v.strip())
    return (s.strip(), None)


def df_state_info(mf, cp):
    """DF 取证快照: cderi 形状 / blksize / max_memory 实际值 / RSH omega 通道缓存。"""
    info = {}
    try:
        wdf = mf.with_df
        info["with_df_max_memory_MB"] = getattr(wdf, "max_memory", None)
        info["mf_max_memory_MB"] = getattr(mf, "max_memory", None)
        try:
            info["blksize_reported"] = int(wdf.get_blksize())
        except Exception as e:
            info["blksize_reported"] = "err:%r" % (e,)
        cderi = getattr(wdf, "_cderi", None)
        if isinstance(cderi, dict):
            info["cderi_shapes"] = {str(k): list(v.shape) for k, v in cderi.items()
                                    if hasattr(v, "shape")}
        elif hasattr(cderi, "shape"):
            info["cderi_shapes"] = {"default": list(cderi.shape)}
        info["auxmol_nao"] = int(wdf.auxmol.nao) if getattr(wdf, "auxmol", None) is not None else None
        rsh = getattr(wdf, "_rsh_df", None)
        if isinstance(rsh, dict):
            chans = {}
            for k, v in rsh.items():
                cd = getattr(v, "_cderi", None)
                if isinstance(cd, dict):
                    chans[str(k)] = {str(kk): list(vv.shape) for kk, vv in cd.items()
                                     if hasattr(vv, "shape")}
                elif hasattr(cd, "shape"):
                    chans[str(k)] = {"default": list(cd.shape)}
                else:
                    chans[str(k)] = "cderi-not-materialized"
            info["rsh_channels"] = chans
            info["rsh_n_channels"] = len(rsh)
    except Exception as e:
        info["error"] = repr(e)
    return info


# ---------------------------------------------------------------- main run
def run_single(args):
    import cupy as cp  # 单体模式入口; suite 父进程绝不 import (子进程隔离)

    knob, knob_val = parse_knob(args.knob)
    tag = args.tag or (("xyz_" + os.path.splitext(os.path.basename(args.xyz))[0]) if args.xyz else args.mol)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    safe_knob = re.sub(r"[^A-Za-z0-9._-]", "-", args.knob or "none")
    jsonl_path = os.path.join(out_dir, "probe_%s_knob-%s.jsonl" % (tag, safe_knob))
    summary_path = os.path.join(out_dir, "probe_%s_knob-%s.summary.json" % (tag, safe_knob))

    tm = VRAMTelemetry(cp, jsonl_path, tag=tag, knob=args.knob or "none")
    last_ok = "init"
    cur = {"stage": None}  # 正在执行的阶段; 异常时精确报 failing_stage
    summary = {"schema": SCHEMA, "tag": tag, "knob": args.knob or "none",
               "cmd": " ".join(sys.argv), "host": platform.node(),
               "python": platform.python_version(),
               "gpu": gpu_name(), "oom": None, "stages_order": []}
    try:
        summary["cupy_version"] = cp.__version__
        summary["cuda_runtime"] = int(cp.cuda.runtime.runtimeGetVersion())
        summary["cuda_driver"] = int(cp.cuda.runtime.driverGetVersion())
        try:
            import gpu4pyscf
            summary["gpu4pyscf_version"] = getattr(gpu4pyscf, "__version__", "unknown")
        except Exception:
            summary["gpu4pyscf_version"] = "import-failed"
        try:
            import pyscf
            summary["pyscf_version"] = getattr(pyscf, "__version__", "unknown")
        except Exception:
            summary["pyscf_version"] = "import-failed"
    except Exception as e:
        tm.close()
        print("[probe] env capture failed: %r" % (e,), flush=True)
        sys.exit(5)

    try:
        cur["stage"] = "setup"
        tm.tick("setup", note="process clean state")
        last_ok = "setup"

        # ---- 池级旋钮 (pool_disable / desc_order); max_memory 在 build_mf 内设
        if knob == "pool_disable":
            cur["stage"] = "knob_pool_disable"
            knob_pool_disable(cp, tm)
        elif knob == "desc_order":
            cur["stage"] = "knob_desc_order"
            ladder = [int(x) for x in args.desc_ladder.split(",") if x.strip()]
            if ladder != sorted(ladder, reverse=True):
                raise SystemExit("--desc-ladder must be strictly descending: %s" % args.desc_ladder)
            knob_desc_order(cp, tm, ladder)
        if knob in ("pool_disable", "desc_order"):
            last_ok = "knob_pre"

        # ---- mol 构建
        cur["stage"] = "mol_build"
        atom, chrg, spin, src = resolve_mol_spec(args)
        from pyscf import gto
        mol = gto.M(atom=atom, basis=args.basis, charge=chrg, spin=spin,
                    unit="Angstrom", verbose=0)
        is_uks = (not args.force_rks) and (mol.spin != 0)
        tm.tick("mol_build", source=src, natoms=mol.natm, nao=mol.nao,
                nao_per_atom=round(mol.nao / max(mol.natm, 1), 2),
                charge=mol.charge, spin=mol.spin, is_uks=is_uks,
                basis=args.basis, xc=args.xc, aux=args.aux, grid_level=args.grid_level)
        last_ok = "mol_build"

        # ---- nao-guard (运行策略阈值, 非物理预测; 防止本次会话直接踩已知 OOM 带)
        cur["stage"] = "nao_guard"
        if args.nao_guard and mol.nao > args.nao_max:
            summary.update({"nao_guard_tripped": True, "nao": int(mol.nao),
                            "nao_max": int(args.nao_max),
                            "note": "guard: nao above policy threshold; "
                                    "rerun with --nao-max to override"})
            tm.tick("nao_guard_tripped", nao=int(mol.nao), nao_max=int(args.nao_max))
            summary["stages_order"] = [r["stage"] for r in tm.records]
            summary["exit"] = 3
            tm.close()
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(_safe_jsonable(summary), f, ensure_ascii=False, indent=1)
            print("[probe] NAO-GUARD tripped: nao=%d > %d; exit 3 (no DF/JK/SCF attempted)"
                  % (mol.nao, args.nao_max), flush=True)
            sys.exit(3)

        # ---- 源码取证 (CPU-only; 对已安装源码 grep, 存 out_dir/gpu4pyscf_jk_source.txt)
        cur["stage"] = "forensics"
        fore = forensic_dump(out_dir, stdout_head=args.forensic_stdout)
        summary["forensics"] = fore
        tm.tick("forensics", path=fore["path"], pkg_dir=fore["pkg_dir"])
        last_ok = "forensics"

        # ---- mf 构建 (1:1 _build_gpu_mf 路径) + DF 对象创建打点
        cur["stage"] = "df_object_created"
        mf = build_mf(mol, args, is_uks)
        tm.tick("df_object_created", is_uks=is_uks,
                mf_max_memory_MB=getattr(mf, "max_memory", None),
                with_df_max_memory_MB=getattr(getattr(mf, "with_df", None), "max_memory", None))
        last_ok = "df_object_created"

        # ---- 初猜 (与批次基线同款 minao)
        cur["stage"] = "init_guess"
        try:
            dm0 = mf.get_init_guess(mol, "minao")
            ig = "minao"
        except Exception:
            dm0 = mf.get_init_guess(mol, "atom")
            ig = "atom"
        if hasattr(dm0, "shape"):
            tm.tick("init_guess", init_guess=ig, dm_shape=list(dm0.shape),
                    dm_bytes=int(dm0.nbytes) if hasattr(dm0, "nbytes") else None)
        else:
            tm.tick("init_guess", init_guess=ig)
        last_ok = "init_guess"

        # ---- with_df.build(): cderi 物化 (预期大头之一; 只测不猜)
        cur["stage"] = "with_df_build"
        mf.with_df.build()
        st = df_state_info(mf, cp)
        summary.update({"blksize_reported": st.get("blksize_reported"),
                        "with_df_max_memory_MB": st.get("with_df_max_memory_MB"),
                        "cderi_shapes": st.get("cderi_shapes"),
                        "auxmol_nao": st.get("auxmol_nao")})
        tm.tick("with_df_build", **st)
        last_ok = "with_df_build"

        # ---- 第一次 get_j (DF-J, omega=0 通道)
        cur["stage"] = "get_j_first"
        vj = mf.get_j(mol, dm0, hermi=1)
        vj_shape = list(vj.shape) if hasattr(vj, "shape") else None
        vj_bytes = int(vj.nbytes) if hasattr(vj, "nbytes") else None
        del vj
        tm.tick("get_j_first", vj_shape=vj_shape, vj_bytes=vj_bytes,
                rsh_n_channels=df_state_info(mf, cp).get("rsh_n_channels"))
        last_ok = "get_j_first"

        # ---- 第一次 get_jk (杂化 K; wB97X-D 的 SR/LR omega 通道应在此显形)
        cur["stage"] = "get_jk_first"
        out = mf.get_jk(dm0, hermi=1)
        shapes = [list(a.shape) for a in out if hasattr(a, "shape")]
        del out
        tm.tick("get_jk_first", out_shapes=shapes, **df_state_info(mf, cp))
        last_ok = "get_jk_first"

        # ---- 第一次 get_veff (SCF 每步真实调用的完整 xc+JK+RSH 路径)
        cur["stage"] = "get_veff_first"
        out_veff = mf.get_veff(mol, dm0, dm_last=None, vhf_last=None, hermi=1)
        del out_veff
        tm.tick("get_veff_first", **df_state_info(mf, cp))
        last_ok = "get_veff_first"

        # ---- 预检释放: 归还池缓存 (碎片化证据: free_blocks 前后计数), 再进 SCF
        cur["stage"] = "preflight_release"
        pool = cp.get_default_memory_pool()
        nfb_before = int(pool.n_free_blocks())
        pool.free_all_blocks()
        tm.tick("preflight_release", n_free_blocks_before=nfb_before,
                note="free_all_blocks before kernel; leftover block count = fragmentation evidence")
        last_ok = "preflight_release"

        # ---- grids.build (grid level 3)
        cur["stage"] = "grids_build"
        mf.grids.level = args.grid_level
        mf.grids.build()
        ngrids = int(mf.grids.weights.size) if getattr(mf.grids, "weights", None) is not None else None
        tm.tick("grids_build", ngrids=ngrids)
        last_ok = "grids_build"

        # ---- SCF.kernel 全程: callback 每 N cycle 打点 (gpu4pyscf scf kernel 支持 callback(locals))
        cycle_box = {"n": -1, "e": None, "ddm": None}

        def _cb(envs):
            try:
                c = int(envs.get("cycle", -1))
                cycle_box["n"] = c
                cycle_box["e"] = envs.get("e_tot", None)
                cycle_box["ddm"] = envs.get("norm_ddm", None)
                if c >= 0 and (c + 1) % TICK_EVERY_CYCLE == 0:
                    e = cycle_box["e"]
                    tm.tick("scf_cycle", cycle=c + 1,
                            e_tot=float(e) if isinstance(e, (int, float)) else str(e))
            except Exception:
                pass

        mf.callback = _cb
        cur["stage"] = "scf_kernel"
        t_kernel = time.perf_counter()
        e_tot = mf.kernel(dm0=dm0)
        kernel_s = time.perf_counter() - t_kernel
        try:
            e_tot_f = float(e_tot)
        except Exception:
            e_tot_f = None
        converged = bool(getattr(mf, "converged", False))
        tm.tick("scf_done", e_tot=e_tot_f, converged=converged,
                last_cycle_seen=cycle_box["n"] + 1, kernel_s=round(kernel_s, 3),
                **df_state_info(mf, cp))
        summary["e_tot"] = e_tot_f
        summary["converged"] = converged
        summary["cycles_run"] = cycle_box["n"] + 1
        summary["kernel_s"] = round(kernel_s, 3)
        last_ok = "scf_done"

        tm.tick("final", note="probe complete")
        summary["stages_order"] = [r["stage"] for r in tm.records]
        summary["peak_device_used"] = int(tm.peak_device_used)
        summary["peak_pool_used"] = int(tm.peak_pool_used)
        summary["ticks"] = tm.records
        summary["nao"] = int(mol.nao)
        summary["natoms"] = int(mol.natm)
        summary["is_uks"] = bool(is_uks)
        summary["exit"] = 0
    except SystemExit:
        tm.close()
        raise
    except Exception as e:
        oom = is_oom_exception(e)
        rep = tm.oom_report(last_ok, cur["stage"] or (last_ok + " -> next"), e)
        if "cycle_box" in locals():
            rep["last_cycle_seen_at_fail"] = cycle_box["n"] + 1
        rep["traceback_tail"] = traceback.format_exc()[-2000:]
        summary["oom"] = rep
        summary["stages_order"] = [r["stage"] for r in tm.records]
        summary["peak_device_used"] = int(tm.peak_device_used)
        summary["peak_pool_used"] = int(tm.peak_pool_used)
        summary["ticks"] = tm.records
        summary["exit"] = 2 if oom else 4
        print("[probe] FAILURE at stage after '%s': %s: %s" % (
            last_ok, type(e).__name__, str(e)[:300]), flush=True)
        print("[probe] OOM-locator: pool_used=%s pool_total=%s n_free_blocks=%d "
              "peak_device=%s device_free_at_oom=%s" % (
                  _gb(rep["pool_used"]), _gb(rep["pool_total"]), rep["n_free_blocks"],
                  _gb(rep["peak_device_used"]), _gb(rep.get("device_free_at_oom"))), flush=True)
    finally:
        tm.close()
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(_safe_jsonable(summary), f, ensure_ascii=False, indent=1)
        print("[probe] summary -> %s" % summary_path, flush=True)
    sys.exit(summary.get("exit", 4))


# ---------------------------------------------------------------- suite / cli
def _clean_argv_without_knob():
    """去掉 --knob 与 --knob-suite 及其值, 保留其余 CLI (供 suite 子进程复用)。"""
    argv = sys.argv[1:]
    out, skip = [], False
    i = 0
    while i < len(argv):
        a = argv[i]
        if skip:
            skip = False
            i += 1
            continue
        if a in ("--knob", "--knob-suite"):
            skip = True
            i += 1
            continue
        if a.startswith("--knob=") or a.startswith("--knob-suite="):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def run_suite(args):
    """父进程编排: 每旋钮一个独立子进程 (隔离池污染), 汇总对比表; 自身不 import cupy。"""
    tag = args.tag or (("xyz_" + os.path.splitext(os.path.basename(args.xyz))[0]) if args.xyz else args.mol)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    modes = [x.strip() for x in args.knob_suite.split(",") if x.strip()]
    boot = os.environ.get("PROBE_STUB_BOOTSTRAP")  # stub 干跑钩子: 子进程先装合成桩
    base_argv = _clean_argv_without_knob()
    results = {}
    for mode in modes:
        safe = re.sub(r"[^A-Za-z0-9._-]", "-", mode)
        outp = os.path.join(out_dir, "probe_%s_knob-%s.summary.json" % (tag, safe))
        if boot:
            cmd = [sys.executable, boot] + base_argv + \
                ["--knob", mode, "--out-dir", out_dir, "--tag", tag]
        else:
            cmd = [sys.executable, os.path.abspath(__file__)] + base_argv + \
                ["--knob", mode, "--out-dir", out_dir, "--tag", tag]
        print("[probe][suite] spawn: %s" % " ".join(shlex.quote(c) for c in cmd), flush=True)
        pr = subprocess.run(cmd)
        rec = {"returncode": pr.returncode, "summary_path": outp}
        if os.path.exists(outp):
            try:
                with open(outp, "r", encoding="utf-8") as f:
                    rec["summary"] = json.load(f)
            except Exception as e:
                rec["summary_error"] = repr(e)
        results[mode] = rec
    suite_rec = {"schema": SCHEMA, "tag": tag, "modes": modes, "results": results}
    # Coordinator 判读要求: desc_order(污染池) vs none(干净池) 峰值差值对, 区分
    # 「碎片化压低 OOM 边界」(delta>0) vs 「纯容量/nao² 标度」(delta≈0) 两个假设。
    base_s = (results.get("none", {}) or {}).get("summary") or {}
    dd_s = (results.get("desc_order", {}) or {}).get("summary") or {}
    if base_s.get("peak_device_used") and dd_s.get("peak_device_used"):
        oom_stage = lambda s: ((s.get("oom") or {}).get("failing_stage")
                               if isinstance(s.get("oom"), dict) else None)
        suite_rec["fragmentation_delta_desc_vs_none"] = {
            "peak_device_used_none": int(base_s["peak_device_used"]),
            "peak_device_used_desc_order": int(dd_s["peak_device_used"]),
            "delta_peak_desc_vs_none": int(dd_s["peak_device_used"]) - int(base_s["peak_device_used"]),
            "pool_total_peak_none": int(base_s.get("pool_total_peak") or 0),
            "pool_total_peak_desc_order": int(dd_s.get("pool_total_peak") or 0),
            "delta_pool_total_desc_vs_none": int(dd_s.get("pool_total_peak") or 0) - int(base_s.get("pool_total_peak") or 0),
            "oom_stage_none": oom_stage(base_s),
            "oom_stage_desc_order": oom_stage(dd_s),
            "verdict_hint": "delta>0 -> fragmentation dominant candidate; delta~=0 -> pure "
                            "capacity/nao^2 scaling; final verdict per README section 4 "
                            "(both values runtime-measured)",
        }
    suite_path = os.path.join(out_dir, "probe_%s_suite.summary.json" % tag)
    with open(suite_path, "w", encoding="utf-8") as f:
        json.dump(_safe_jsonable(suite_rec), f, ensure_ascii=False, indent=1)
    print("[probe][suite] comparison (runtime-measured only):", flush=True)
    for mode, rec in results.items():
        s = rec.get("summary") or {}
        oom = (s.get("oom") or {}) if isinstance(s.get("oom"), dict) else {}
        print("[probe][suite] %-22s rc=%s peak=%s pool_total_peak=%s oom_stage=%s "
              "blksize=%s with_df_max_memory=%sMB" % (
                  mode, rec["returncode"], _gb(s.get("peak_device_used") or 0),
                  _gb(s.get("pool_total_peak") or 0),
                  oom.get("failing_stage") or "-",
                  s.get("blksize_reported"), s.get("with_df_max_memory_MB")), flush=True)
    if "fragmentation_delta_desc_vs_none" in suite_rec:
        d = suite_rec["fragmentation_delta_desc_vs_none"]
        print("[probe][suite] fragmentation_delta(desc-none): d_peak=%+.3fGB "
              "(none=%s desc=%s) d_pool_total=%+.3fGB oom(none=%s desc=%s)" % (
                  d["delta_peak_desc_vs_none"] / (1024 ** 3),
                  _gb(d["peak_device_used_none"]), _gb(d["peak_device_used_desc_order"]),
                  d["delta_pool_total_desc_vs_none"] / (1024 ** 3),
                  d["oom_stage_none"] or "-", d["oom_stage_desc_order"] or "-"), flush=True)
    print("[probe][suite] wrote %s" % suite_path, flush=True)


def main():
    ap = argparse.ArgumentParser(description="gpu4pyscf DF-JK OOM VRAM probe (single-system, stage-level)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mol", help="ROST61 preset dir name (e.g. m54) under --data-root")
    src.add_argument("--xyz", help="generic xyz path (with --charge/--spin)")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--charge", type=int, default=0, help="charge for --xyz input")
    ap.add_argument("--spin", type=int, default=0, help="spin (2S) for --xyz input")
    ap.add_argument("--basis", default="def2-TZVP")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--aux", default="def2-universal-jkfit")
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--conv-tol", type=float, default=1e-8)
    ap.add_argument("--max-cycle", type=int, default=100)
    ap.add_argument("--force-rks", action="store_true", help="even when spin!=0")
    ap.add_argument("--nao-guard", action="store_true",
                    help="abort (exit 3) when nao > --nao-max before any DF/JK/SCF")
    ap.add_argument("--nao-max", type=int, default=DEFAULT_NAO_MAX,
                    help="policy threshold for --nao-guard (default %(default)s; operational, not physics)")
    ap.add_argument("--knob", default="none",
                    help="none | max_memory:<MB> | pool_disable | desc_order")
    ap.add_argument("--desc-ladder", default=DEFAULT_LADDER_MB,
                    help="comma MB list, MUST be descending; desc_order ladder")
    ap.add_argument("--knob-suite", default="",
                    help="comma list of knob modes (default set: %s); one isolated subprocess per mode" % SUITE_DEFAULT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--tag", default="")
    ap.add_argument("--forensic-stdout", action="store_true",
                    help="also print key forensic function bodies to stdout")
    args = ap.parse_args()

    if args.knob_suite:
        run_suite(args)
        sys.exit(0)
    run_single(args)


if __name__ == "__main__":
    main()
