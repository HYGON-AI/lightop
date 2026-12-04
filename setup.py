# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
from typing import List, Optional, Union
import glob
import runpy
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, ROCM_HOME
from setuptools import find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from packaging import version
from get_version import get_version, get_dtk_version

def _get_pytorch_version_int():
    version=torch.__version__.split('.') # '2.9.0'
    return int(version[0])*100+int(version[1])*10+int(version[2])

dtk_version = get_dtk_version(ROCM_HOME)
torch_version = _get_pytorch_version_int()

# Load metadata directly: importing lightop would require built extensions.
_core = runpy.run_path(
    str(Path(__file__).resolve().parent / "python/lightop/core.py")
)
MODULES = _core["MODULES"]
try:
    LIGHTOP_MODULES = _core["select_modules"](os.environ)
except ValueError as exc:
    raise SystemExit(str(exc)) from None
BUILD_FULL = not LIGHTOP_MODULES
BUILD_MODULES = LIGHTOP_MODULES or tuple(MODULES)


def _find_rocm_home() -> Optional[str]:
    rocm_home = os.environ.get('ROCM_HOME') or os.environ.get('ROCM_PATH')
    if rocm_home is None:
        try:
            pipe_hipcc = subprocess.Popen(
                ["which hipcc | xargs readlink -f"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
            hipcc, _ = pipe_hipcc.communicate()
            rocm_home = os.path.dirname(os.path.dirname(hipcc.decode().rstrip('\r\n')))
            if os.path.basename(rocm_home) == 'hip':
                rocm_home = os.path.dirname(rocm_home)
        except Exception:
            rocm_home = '/opt/rocm'
            if not os.path.exists(rocm_home):
                rocm_home = None
    if rocm_home and torch.version.hip is None:
        print(f"No ROCm runtime is found, using ROCM_HOME='{rocm_home}'")
    return rocm_home


def _resolve_rocm_archs() -> List[str]:
    dtk_ver = int(str(dtk_version)[:4])  # dtk命名问题25042和2604  取前四位比较
    if dtk_ver >= 2604:  # dtk>=26042 can support gfx938
        default_archs = 'gfx928;gfx936;gfx938'
        if dtk_ver >= 2610:
            default_archs += ';gfx92a'
        archs = os.environ.get('PYTORCH_ROCM_ARCH', default_archs)
    else:
        archs = os.environ.get('PYTORCH_ROCM_ARCH', 'gfx906;gfx926;gfx928;gfx936')
    return [arch for arch in archs.split(';') if arch]


def _build_rocm_arch_flags(
    cflags: Optional[List[str]],
    max_threads_per_block: int,
    extra_flags: Optional[List[str]] = None,
    skip_limits_on_amdgpu_target: bool = False,
) -> List[str]:
    has_amdgpu_target = cflags is not None and any('amdgpu-target' in flag for flag in cflags)
    if has_amdgpu_target:
        flags = ['-fno-gpu-rdc']
        if skip_limits_on_amdgpu_target:
            return flags
    else:
        flags = [f'--offload-arch={arch}' for arch in _resolve_rocm_archs()]
        flags.append('-fno-gpu-rdc')
    flags.append(f'--gpu-max-threads-per-block={max_threads_per_block}')
    if extra_flags:
        flags.extend(extra_flags)
    return flags


def _get_rocm_arch_flags(cflags: Optional[List[str]] = None) -> List[str]:
    return _build_rocm_arch_flags(cflags, 1024, skip_limits_on_amdgpu_target=True)


def _get_rocm_arch_flags_marlin_w4a8(cflags: Optional[List[str]] = None) -> List[str]:
    return _build_rocm_arch_flags(cflags, 512, ['-mllvm', '-enable-num-vgprs-512=true'])


# 4 warp
def _get_rocm_arch_flags_marlin_w4a16(cflags: Optional[List[str]] = None) -> List[str]:
    return _build_rocm_arch_flags(cflags, 256)


_ARCH_PROFILE_FLAG_FNS = {
    "default": _get_rocm_arch_flags,
    "marlin_w4a16": _get_rocm_arch_flags_marlin_w4a16,
    "marlin_w4a8": _get_rocm_arch_flags_marlin_w4a8,
}


ROCM_HOME = _find_rocm_home()
IS_HIP_EXTENSION = True if ((ROCM_HOME is not None) and (torch.version.hip is not None)) else False
COMMON_HIP_FLAGS = [
    '-fPIC',
    '-D__HIP_PLATFORM_HCC__=1',
    '-D__HIP_PLATFORM_AMD__=1',
    '-DUSE_ROCM=1',
]

COMMON_HIPCC_FLAGS = [
    '-DCUDA_HAS_FP16=1',
]


def is_ninja_available():
    try:
        subprocess.check_output('ninja --version'.split())
    except Exception:
        return False
    else:
        return True


def verify_ninja_availability():
    if not is_ninja_available():
        raise RuntimeError("Ninja is required to load C++ extensions")


def _is_cuda_file(path: str) -> bool:
    valid_ext = ['.cu', '.cuh']
    if IS_HIP_EXTENSION:
        valid_ext.append('.hip')
    return os.path.splitext(path)[1] in valid_ext


def _join_rocm_home(*paths) -> str:
    if ROCM_HOME is None:
        raise EnvironmentError('ROCM_HOME environment variable is not set. ')
    return os.path.join(ROCM_HOME, *paths)

def get_rocm_version():
    version_str = torch.version.hip
    if version_str is None:
        return None
    parts = [int(x) for x in version_str.split('.')]
    version = parts[0] * 10000 + parts[1] * 100 + int((str(parts[2])[:2]) if len(parts) > 2 else 0)
    # version = parts[0] * 10000 + parts[1] * 100
    return version

ROCM_VERSION = get_rocm_version()

def _write_ninja_file(path, cflags, post_cflags, cuda_cflags, cuda_post_cflags, sources,
                      objects, ldflags, library_target, with_cuda) -> None:
    def sanitize_flags(flags):
        if flags is None:
            return []
        else:
            return [flag.strip() for flag in flags]

    cflags = sanitize_flags(cflags)
    post_cflags = sanitize_flags(post_cflags)
    cuda_cflags = sanitize_flags(cuda_cflags)
    cuda_post_cflags = sanitize_flags(cuda_post_cflags)
    ldflags = sanitize_flags(ldflags)
    assert len(sources) == len(objects)
    assert len(sources) > 0
    compiler = os.environ.get('CXX', 'c++')
    config = ['ninja_required_version = 1.3']
    config.append(f'cxx = {compiler}')
    if with_cuda:
        if IS_HIP_EXTENSION:
            nvcc = _join_rocm_home('bin', 'hipcc')
        config.append(f'nvcc = {nvcc}')
    flags = [f'cflags = {" ".join(cflags)}']
    flags.append(f'post_cflags = {" ".join(post_cflags)}')
    if with_cuda:
        flags.append(f'cuda_cflags = {" ".join(cuda_cflags)}')
        flags.append(f'cuda_post_cflags = {" ".join(cuda_post_cflags)}')
    flags.append(f'ldflags = {" ".join(ldflags)}')
    sources = [os.path.abspath(file) for file in sources]
    compile_rule = ['rule compile']
    compile_rule.append('  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out $post_cflags')
    compile_rule.append('  description = Compiling $in')
    compile_rule.append('  depfile = $out.d')
    compile_rule.append('  deps = gcc')
    if with_cuda:
        cuda_compile_rule = ['rule cuda_compile']
        nvcc_gendeps = ''
        required_cuda_version = version.parse('10.2')
        has_cuda_version = torch.version.cuda is not None
        if has_cuda_version and version.parse(torch.version.cuda) >= required_cuda_version:
            cuda_compile_rule.append('  depfile = $out.d')
            cuda_compile_rule.append('  deps = gcc')
        cuda_compile_rule.append(
            f'  command = $nvcc {nvcc_gendeps} $cuda_cflags -c $in -o $out $cuda_post_cflags')
        cuda_compile_rule.append('  description = Compiling $in')
    build = []
    for source_file, object_file in zip(sources, objects):
        is_cuda_source = _is_cuda_file(source_file) and with_cuda
        rule = 'cuda_compile' if is_cuda_source else 'compile'
        source_file = source_file.replace(" ", "$ ")
        object_file = object_file.replace(" ", "$ ")
        build.append(f'build {object_file}: {rule} {source_file}')
    if library_target is not None:
        link_rule = ['rule link']
        link_rule.append('  command = $cxx $in $ldflags -o $out')
        link_rule.append('  description = Linking $out')
        link = [f'build {library_target}: link {" ".join(objects)}']
        default = [f'default {library_target}']
    else:
        link_rule, link, default = [], [], []
    blocks = [config, flags, compile_rule]
    if with_cuda:
        blocks.append(cuda_compile_rule)
    blocks += [link_rule, build, link, default]
    with open(path, 'w') as build_file:
        for block in blocks:
            lines = '\n'.join(block)
            build_file.write(f'{lines}\n\n')


def _get_num_workers(verbose: bool) -> Optional[int]:
    max_jobs = os.environ.get('MAX_JOBS') #设置编译的线程数
    #max_jobs = '32'
    if max_jobs is not None and max_jobs.isdigit():
        if verbose:
            print(f'Using envvar MAX_JOBS ({max_jobs}) as the number of workers...')
        return int(max_jobs)
    if verbose:
        print('Allowing ninja to set a default number of workers... ')
    return None


def _run_ninja_build(build_directory: str, verbose: bool, error_prefix: str) -> None:
    # Keep compiler flags, including the real HIP platform macro, in the build
    # itself while preventing the full command line from reaching user output.
    command = ['ninja']
    num_workers = _get_num_workers(verbose)
    if num_workers is not None:
        command.extend(['-j', str(num_workers)])
    env = os.environ.copy()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                cwd=build_directory, check=False, env=env)
        output = result.stdout or b''
        output = output.replace(b'-D__HIP_PLATFORM_AMD__=1', b'-D<platform-macro-redacted>=1')
        output = output.replace(b'__HIP_PLATFORM_AMD__', b'<platform-macro-redacted>')
        if verbose and output:
            sys.stdout.write(output.decode('utf-8', 'replace'))
            sys.stdout.flush()
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, command, output=output)
    except subprocess.CalledProcessError as e:
        _, error, _ = sys.exc_info()
        message = error_prefix
        if hasattr(error, 'output') and error.output:  # type: ignore[union-attr]
            message += f": {error.output.decode('utf-8', 'replace')}"  # type: ignore[union-attr]
        raise RuntimeError(message) from e

def _write_ninja_file_and_compile_objects(sources: List[str], objects, cflags, post_cflags, cuda_cflags,
                                          cuda_post_cflags, build_directory: str, verbose: bool,
                                          with_cuda: Optional[bool]) -> None:
    verify_ninja_availability()
    compiler = os.environ.get('CXX', 'c++')
    if with_cuda is None:
        with_cuda = any(map(_is_cuda_file, sources))
    build_file_path = os.path.join(build_directory, 'build.ninja')
    if verbose:
        print(f'Emitting ninja build file {build_file_path}...')
    _write_ninja_file(path=build_file_path, cflags=cflags, post_cflags=post_cflags, cuda_cflags=cuda_cflags,
                      cuda_post_cflags=cuda_post_cflags, sources=sources, objects=objects, ldflags=None,
                      library_target=None, with_cuda=with_cuda)
    if verbose:
        print('Compiling objects...')
    _run_ninja_build(
        build_directory,
        verbose,
        error_prefix='Error compiling objects for extension')

min_supported_cpython = "0x03090000"  # Python 3.9 hexcode

class BuildReleaseExtension(BuildExtension):
    def __init__(self, *args, **kwargs) -> None:
        super(BuildReleaseExtension, self).__init__(*args, **kwargs)

    def _add_compile_flag(self, extension, flag):
        # setuptools can rerun build_ext when building in-place and a wheel in
        # one invocation. Keep PyTorch's injected flags stable across runs.
        args = extension.extra_compile_args
        groups = args.values() if isinstance(args, dict) else (args,)
        for flags in groups:
            if flag not in flags:
                flags.append(flag)

    def run(self):
        super().run()
        if not self.dry_run:
            # Only this build's extensions belong in a wheel. In-place source
            # extensions are kept so rebuilding one family preserves the others.
            expected = {Path(self.build_lib, self.get_ext_filename(ext.name)).resolve()
                        for ext in self.extensions}
            package = Path(self.build_lib) / "lightop"
            for directory in (package, package / "_ext"):
                for artifact in directory.glob("*.so"):
                    if artifact.resolve() not in expected:
                        artifact.unlink()
        if not self.dry_run and self.extensions:
            modules = ", ".join(LIGHTOP_MODULES) if LIGHTOP_MODULES else "full"
            print(f"\n[LightOp] Build succeeded: {modules}")

    def build_extensions(self) -> None:
        self._check_abi()
        cuda_ext = False
        extension_iter = iter(self.extensions)
        extension = next(extension_iter, None)
        while not cuda_ext and extension:
            for source in extension.sources:
                _, ext = os.path.splitext(source)
                if ext == '.cu':
                    cuda_ext = True
                    break
            extension = next(extension_iter, None)

        if torch_version < 290:
            for extension in self.extensions:
                if isinstance(extension.extra_compile_args, dict):
                    for ext in ['cxx', 'nvcc']:
                        if ext not in extension.extra_compile_args:
                            extension.extra_compile_args[ext] = []
                self._add_compile_flag(extension, '-DTORCH_API_INCLUDE_EXTENSION_H')
                for name in ["COMPILER_TYPE", "STDLIB", "BUILD_ABI"]:
                    val = getattr(torch._C, f"_PYBIND11_{name}")
                    self._add_compile_flag(extension, f'-DPYBIND11_{name}="{val}"')
                self._define_torch_extension_name(extension)
                self._add_gnu_cpp_abi_flag(extension)
        else:
            # 从这里开始，使用与PyTorch 2.9.1完全一致的逻辑
            #IS_HIP_EXTENSION = True  # 根据你的实际情况设置
            IS_WINDOWS = False  # 根据你的实际情况设置
            
            for extension in self.extensions:
                # 注意：这里增加了'sycl'支持，与2.9.1一致
                if isinstance(extension.extra_compile_args, dict):
                    for ext in ['cxx', 'nvcc', 'sycl']:
                        if ext not in extension.extra_compile_args:
                            extension.extra_compile_args[ext] = []

                self._add_compile_flag(extension, '-DTORCH_API_INCLUDE_EXTENSION_H')
                self._add_compile_flag(extension, f'-DROCM_VERSION={ROCM_VERSION}')

                # HIP扩展处理（根据你的需要保留或删除）
                if True: #IS_HIP_EXTENSION:
                    self._hipify_compile_flags(extension)

                # Python有限API支持（根据你的需要保留或删除）
                if extension.py_limited_api:
                    # 你需要定义min_supported_cpython变量
                    # 例如：min_supported_cpython = '0x03070000'  # Python 3.7
                    self._add_compile_flag(extension, f'-DPy_LIMITED_API={min_supported_cpython}')
                
                self._define_torch_extension_name(extension)
                # 注意：这里移除了 _add_gnu_cpp_abi_flag 调用
        
        self.compiler.src_extensions += ['.cu', '.cuh', '.hip']

        def append_cxx_std_if_no_std_present(cflags) -> None:
            cpp_format_prefix = '/{}:' if self.compiler.compiler_type == 'msvc' else '-{}='
            cpp_flag_prefix = cpp_format_prefix.format('std')
            cpp_standard = (
                'c++20'
                if version.parse(torch.__version__.split('+')[0]) >= version.parse('2.14')
                else 'c++17'
            )
            cpp_flag = cpp_flag_prefix + cpp_standard
            if not any(flag.startswith(cpp_flag_prefix) for flag in cflags):
                cflags.append(cpp_flag)

        def convert_to_absolute_paths_inplace(paths):
            if paths is not None:
                for i in range(len(paths)):
                    if not os.path.isabs(paths[i]):
                        paths[i] = os.path.abspath(paths[i])

        def unix_wrap_ninja_compile(sources, output_dir=None, macros=None, include_dirs=None, debug=0,
                                    extra_preargs=None, extra_postargs=None, depends=None):
            output_dir = os.path.abspath(output_dir)
            convert_to_absolute_paths_inplace(self.compiler.include_dirs)
            _, objects, extra_postargs, pp_opts, _ = \
                self.compiler._setup_compile(output_dir, macros, include_dirs, sources, depends, extra_postargs)
            common_cflags = self.compiler._get_cc_args(pp_opts, debug, extra_preargs)
            extra_cc_cflags = self.compiler.compiler_so[1:]
            if (debug):
                print("debug mode")
            else:
                if('-g' in extra_cc_cflags):
                    extra_cc_cflags.remove('-g')
                if('-Wall' in extra_cc_cflags):
                    extra_cc_cflags.remove('-Wall')
                print("release mode")

            arch_profile = getattr(self, "_current_arch_profile", "default")
            arch_flags_fn = _ARCH_PROFILE_FLAG_FNS.get(arch_profile)
            if arch_flags_fn is None:
                raise ValueError(f"Unknown arch_profile: {arch_profile!r}")

            with_cuda = any(map(_is_cuda_file, sources))

            if isinstance(extra_postargs, dict):
                post_cflags = list(extra_postargs['cxx'])
            else:
                post_cflags = list(extra_postargs)
            if IS_HIP_EXTENSION:
                post_cflags = COMMON_HIP_FLAGS + post_cflags
            append_cxx_std_if_no_std_present(post_cflags)

            cuda_cflags = None
            cuda_post_cflags = None
            if with_cuda:
                if isinstance(extra_postargs, dict):
                    cuda_post_cflags = list(extra_postargs['nvcc'])
                else:
                    cuda_post_cflags = list(extra_postargs)
                if IS_HIP_EXTENSION:
                    cuda_post_cflags = cuda_post_cflags + arch_flags_fn(cuda_post_cflags)
                    cuda_post_cflags = COMMON_HIP_FLAGS + COMMON_HIPCC_FLAGS + cuda_post_cflags
                append_cxx_std_if_no_std_present(cuda_post_cflags)
                cuda_cflags = [shlex.quote(f) for f in common_cflags]
                cuda_post_cflags = [shlex.quote(f) for f in cuda_post_cflags]

            _write_ninja_file_and_compile_objects(
                sources=sources,
                objects=objects,
                cflags=[shlex.quote(f) for f in extra_cc_cflags + common_cflags],
                post_cflags=[shlex.quote(f) for f in post_cflags],
                cuda_cflags=cuda_cflags,
                cuda_post_cflags=cuda_post_cflags,
                build_directory=output_dir,
                verbose=True,
                with_cuda=with_cuda
            )

            return objects

        self.compiler.compile = unix_wrap_ninja_compile
        build_ext.build_extensions(self)

    def build_extension(self, ext):
        # Keep each extension's object cache independent of the build selection.
        orig_temp = self.build_temp
        orig_profile = getattr(self, "_current_arch_profile", "default")
        self.build_temp = os.path.join(
            orig_temp, str(ext.name).replace('.', '__'))
        self._current_arch_profile = getattr(ext, "_arch_profile", "default")
        try:
            super().build_extension(ext)
        finally:
            self.build_temp = orig_temp
            self._current_arch_profile = orig_profile


def torch_version_over110():
    version=torch.__version__.split('.')
    return int(version[0])*100+int(version[1])>110

def torch_version_over2120():
    version=torch.__version__.split('.')
    return int(version[0])*100+int(version[1])>=212

def get_extensions():
    extensions = []
    include_dirs = []
    define_macros = []

    # 全局默认编译选项
    extra_compile_args = {'cxx': ['-O3','-ldl', '-lrocblas','-w'], 'nvcc': ['-O3','-ldl', '-lrocblas','-w','-mllvm -enable-num-vgprs-512=true', '-DHIP_ENABLE_WARP_SYNC_BUILTINS']}
    if torch_version_over110():
        extra_compile_args['nvcc'].append('-DTORCH_VERSION_OVER_110')
    if torch_version >= 290:
        extra_compile_args['nvcc'].append('-DTORCH_VERSION_OVER_290')
    if torch_version_over2120():
        extra_compile_args['nvcc'].append('-DTORCH_VERSION_OVER_2120')
    # 源码清单：按算子家族显式列出，不含递归 glob。
    # 已整体迁入 module_registry.json 的家族目录不在此列，避免把被 #include 的
    # 内部 .cu（如 moe_marlin_gemm/*、moe_gemm/w4a8/gemm2_prefill.cu）编入 _C。
    _CSRC_DIRS = [
        ('.', '*.cu'),
        ('asm', '*.cu'),
        ('awq_w4a16_gemm', '*.cu'),
        ('common', '*.cpp'),
        ('kernels', '*.cu'),
        ('kernels/blockwise_scaling', '*.cu'),
        ('kernels/bmm_scale', '*.cu'),
        ('kernels/concat', '*.cu'),
        ('kernels/cp_output', '*.cu'),
        ('kernels/gated_activation', '*.cu'),
        ('kernels/grid_sample', '*.cu'),
        ('kernels/kvcache', '*.cu'),
        ('kernels/loss', '*.cu'),
        ('kernels/mla', '*.cu'),
        ('kernels/per_token_quant', '*.cu'),
        ('kernels/polyfill', '*.cu'),
        ('kernels/sampling', '*.cu'),
        ('kernels/scaledmask', '*.cu'),
        ('kernels/softmax', '*.cu'),
        ('kernels/topk', '*.cu'),
        ('lmslimquant_native', '*.cpp'),
        ('lmslimquant_native/awq', '*.cu'),
        ('lmslimquant_native/gptq', '*.cu'),
        ('lmslimquant_native/hipblaslt', '*.cu'),
        ('lmslimquant_native/smoothquant', '*.cpp'),
        ('lmslimquant_native/torch_bridge', '*.cu'),
        ('minimax31/decode_lt', '*.cpp'),
        ('pybind', '*.cpp'),
    ]

    module_sources = {}
    seen_module_sources = {}
    for name in BUILD_MODULES:
        sources = []
        for pattern in MODULES[name]["sources"]:
            matches = sorted(glob.glob(pattern))
            if not matches:
                raise ValueError(f"{name}: source pattern matched no files: {pattern}")
            sources.extend(matches)
        deduped = list(dict.fromkeys(sources))
        for src in deduped:
            resolved = str(Path(src).resolve())
            prev = seen_module_sources.get(resolved)
            if prev is not None:
                raise ValueError(f"Duplicate module source {src!r} in {prev!r} and {name!r}")
            seen_module_sources[resolved] = name
        module_sources[name] = deduped

    indexer_prep = "./csrc/kernels/mla/dsv41_indexer_prep.cu"
    op_files = []
    if BUILD_FULL:
        for _src_dir, _src_pat in _CSRC_DIRS:
            op_files += glob.glob(f'./csrc/{_src_dir}/{_src_pat}')
        # This source defines a standalone extension with stricter FP contraction.
        migrated = {str(Path(source).resolve())
                    for sources in module_sources.values() for source in sources}
        migrated.add(str(Path(indexer_prep).resolve()))
        op_files = [source for source in op_files
                    if str(Path(source).resolve()) not in migrated]

    extension = CUDAExtension
    # 迁移后只需要两个搜索根：csrc/ 与 csrc/include/。
    # 跨目录引用一律写成显式相对路径，不再为每个子目录单列一条。
    include_dirs.append(os.path.abspath('./csrc/'))
    include_dirs.append(os.path.abspath('./csrc/include/'))
    rocm_home=_find_rocm_home()
    include_dirs.append(rocm_home+'/hiprand/include')
    include_dirs.append(rocm_home+'/rocrand/include')
    
    if BUILD_FULL:
        # Remaining operators; migrated families are built separately below.
        ext_ops = extension(
            name="lightop._C",
            sources=op_files,
            include_dirs=list(include_dirs),
            libraries=['rocblas', 'hipblas', 'hipblaslt'],
            library_dirs=[os.path.join(rocm_home, 'lib')],
            define_macros=define_macros,
            extra_compile_args=extra_compile_args)

        extensions.append(ext_ops)
        extensions.append(extension(
            name="lightop._router_gemm",
            sources=["./csrc/router/router_gemm.cu"],
            extra_compile_args={"nvcc": ["-O3"]},
        ))
        extensions.append(extension(
            name="lightop._dsv41_prep",
            sources=[indexer_prep],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-ffp-contract=off"]},
        ))

    # Each family supplies only its additions to the common build settings.
    for name in BUILD_MODULES:
        spec = MODULES[name]
        sources = module_sources[name]
        arch_profile = spec.get("arch_profile", "default")
        module_compile_args = {k: list(v) for k, v in extra_compile_args.items()}
        if arch_profile in ("marlin_w4a16", "marlin_w4a8"):
            # Marlin profiles control VGPR and thread-block limits in _ARCH_PROFILE_FLAG_FNS.
            module_compile_args["nvcc"] = [
                flag for flag in module_compile_args.get("nvcc", [])
                if flag != "-mllvm -enable-num-vgprs-512=true"
            ]
        for compiler, flags in spec["extra_compile_args"].items():
            module_compile_args.setdefault(compiler, []).extend(flags)
        mod_ext = extension(
            name=spec["extension"],
            sources=sources,
            include_dirs=list(include_dirs) + [
                os.path.abspath(path) for path in spec["include_dirs"]
            ],
            libraries=['rocblas', 'hipblas', 'hipblaslt'],
            library_dirs=[os.path.join(rocm_home, 'lib')],
            define_macros=define_macros,
            extra_compile_args=module_compile_args,
        )
        mod_ext._arch_profile = arch_profile
        extensions.append(mod_ext)

    return extensions

def _get_pytorch_version():
    if "PYTORCH_VERSION" in os.environ:
        return f"{os.environ['PYTORCH_VERSION']}"
    return torch.__version__


pytorch_dep = 'torch'
if os.getenv('PYTORCH_VERSION'):
    pytorch_dep += "==" + os.getenv('PYTORCH_VERSION')

PACKAGE_RESOURCE_DIRS = {
    "configs": "configs",
    "hsa": "hsa",
    "lib": "lib",
    "third_party/librarygemmbiasf": "librarygemmbiasf",
    "third_party/librarygemmdbiasb": "librarygemmdbiasb",
}


class BuildPyWithResources(build_py):
    """Copy repository-level runtime resources into the installed package."""

    def run(self):
        super().run()
        package_root = os.path.join(self.build_lib, "lightop")
        for source, destination in PACKAGE_RESOURCE_DIRS.items():
            # Static archives are build inputs only. Keep them in the repository's
            # shared lib/ tree without copying them into the installed wheel.
            ignore = shutil.ignore_patterns("static") if source == "lib" else None
            shutil.copytree(
                source,
                os.path.join(package_root, destination),
                dirs_exist_ok=True,
                ignore=ignore,
            )
        # Legacy egg installs do not copy license_files into EGG-INFO. Keep
        # these materials in the package as well as wheel license metadata.
        license_root = os.path.join(package_root, "licenses")
        os.makedirs(license_root, exist_ok=True)
        for source in self.distribution.metadata.license_files or []:
            self.copy_file(source, os.path.join(license_root, os.path.basename(source)))


setup(
    name='lightop',
    version=get_version(ROCM_HOME),
    description='Torch Fast Operator Foundation',
    keywords='CV, NLP',
    license_files=[
        'LICENSE',
        'THIRD_PARTY_NOTICES.md',
        'third_party/licenses/LICENSE-aiter',
        'third_party/librarygemmbiasf/LICENSE-half-2.1.0',
    ],
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    include_package_data=False,
    package_data={
        'lightop': [
            "module_registry.json",
            "licenses/*",
            "lib/*",
            "librarygemmbiasf/*",
            "librarygemmdbiasb/*",
            "hsa/*",
            "hsa/*/*",
            "hsa/*/*/*",
            "hsa/*/*/*/*",
            "configs/*"
        ]
    },
    ext_modules=get_extensions(),
    cmdclass={
        'build_ext': BuildReleaseExtension,
        'build_py': BuildPyWithResources,
    },
    zip_safe=False,
    install_requires=[
         pytorch_dep,
     ],
)
