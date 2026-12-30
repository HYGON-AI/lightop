# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
from typing import List, Optional, Union
import glob
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, ROCM_HOME
from setuptools import find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from packaging import version
from get_version import get_version, get_dtk_version, get_git_repository

def _get_pytorch_version_int():
    version=torch.__version__.split('.') # '2.9.0'
    return int(version[0])*100+int(version[1])*10+int(version[2])

dtk_version = get_dtk_version(ROCM_HOME)
torch_version = _get_pytorch_version_int()


def _find_rocm_home() -> Optional[str]:
    rocm_home = os.environ.get('ROCM_HOME') or os.environ.get('ROCM_PATH')
    if rocm_home is None:
        try:
            pipe_aicc = subprocess.Popen(
                ["which aicc | xargs readlink -f"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
            aicc, _ = pipe_aicc.communicate()
            rocm_home = os.path.dirname(os.path.dirname(aicc.decode().rstrip('\r\n')))
            if os.path.basename(rocm_home) == 'hip':
                rocm_home = os.path.dirname(rocm_home)
        except Exception:
            rocm_home = '/opt/rocm'
            if not os.path.exists(rocm_home):
                rocm_home = None
    if rocm_home and torch.version.hip is None:
        print(f"No ROCm runtime is found, using ROCM_HOME='{rocm_home}'")
    return rocm_home


def _get_rocm_arch_flags(cflags: Optional[List[str]] = None) -> List[str]:
    if cflags is not None:
        for flag in cflags:
            if 'amdgpu-target' in flag:
                return ['-fno-gpu-rdc']
    dtk_ver = int(str(dtk_version)[:4])  # dtk命名问题25042和2604  取前四位比较
    if dtk_ver >= 2604:  # dtk>=26042 can support gfx938
        #archs = os.environ.get('PYTORCH_ROCM_ARCH', 'gfx906;gfx926;gfx928;gfx936;gfx938')
        default_archs = 'gfx928;gfx936;gfx938'
        if dtk_ver >= 2610:
            default_archs += ';gfx92a'
        if dtk_ver >= 2704:
            default_archs += ';gfx946'
        archs = os.environ.get('PYTORCH_ROCM_ARCH', default_archs)
    else:
        archs = os.environ.get('PYTORCH_ROCM_ARCH', 'gfx906;gfx926;gfx928;gfx936')
    flags = ['--offload-arch=%s' % arch for arch in archs.split(';')]
    flags += ['-fno-gpu-rdc']
    flags +=['--gpu-max-threads-per-block=1024']
    return flags

def _get_rocm_arch_flags_marlin_w4a8(cflags: Optional[List[str]] = None) -> List[str]:
    dtk_ver = int(str(dtk_version)[:4])
    if dtk_ver >= 2604:  # dtk>=26042 can support gfx938
        default_archs = 'gfx906;gfx926;gfx928;gfx936;gfx938'
        if dtk_ver >= 2610:
            default_archs += ';gfx92a'
        if dtk_ver >= 2704:
            default_archs += ';gfx946'
        archs = os.environ.get('PYTORCH_ROCM_ARCH', default_archs)
    else:
        archs = os.environ.get('PYTORCH_ROCM_ARCH', 'gfx906;gfx926;gfx928;gfx936')
    flags = ['--offload-arch=%s' % arch for arch in archs.split(';')]
    flags +=['--gpu-max-threads-per-block=512']
    #flags +=['-mllvm']
    #flags +=['-enable-num-vgprs-512=true']
    flags +=['--save-temps']
    return flags
# 4 warp
def _get_rocm_arch_flags_marlin_w4a16(cflags: Optional[List[str]] = None) -> List[str]:
    dtk_ver = int(str(dtk_version)[:4])
    if dtk_ver >= 2604:  # dtk>=26042 can support gfx938
        default_archs = 'gfx906;gfx926;gfx928;gfx936;gfx938'
        if dtk_ver >= 2610:
            default_archs += ';gfx92a'
        if dtk_ver >= 2704:
            default_archs += ';gfx946'
        archs = os.environ.get('PYTORCH_ROCM_ARCH', default_archs)
    else:
        archs = os.environ.get('PYTORCH_ROCM_ARCH', 'gfx906;gfx926;gfx928;gfx936')
    flags = ['--offload-arch=%s' % arch for arch in archs.split(';')]
    flags +=['--gpu-max-threads-per-block=256']
    # flags +=['-mllvm']
    # flags +=['-enable-num-vgprs-512=true']
    # flags +=['--save-temps']
    return flags


ROCM_HOME = _find_rocm_home()
IS_HIP_EXTENSION = True if ((ROCM_HOME is not None) and (torch.version.hip is not None)) else False
COMMON_HIP_FLAGS = [
    '-fPIC',
    '-D__HIP_PLATFORM_HCC__=1',
    '-D__HIP_PLATFORM_AMD__=1',
    '-DUSE_ROCM=1',
]

COMMON_AICC_FLAGS = [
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
            nvcc = _join_rocm_home('bin', 'aicc')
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
        # Keep gfx946 paged MQA on conventional VGPR allocation. DTK 2704
        # otherwise emits Ebarrier slot initialization at kernel entry.
        if (source_file.endswith('/paged_mqa_logits/paged_mqa_logits.hip')
                and cuda_post_cflags and '--offload-arch=gfx946' in cuda_post_cflags):
            local_flags = [f for f in cuda_post_cflags if 'support-512-vgprs' not in f]
            local_flags.append('-mllvm=-hcu-clear-ebarrier-slots-on-entry=false')
            build.append('  cuda_post_cflags = ' + ' '.join(local_flags))
        # Compile gfx946 WDRA KDA prefill kernels at -O2 with local-wave VGPR allocation
        # so asymmetric 4W-DMA@32 + 4C@224 stays at 0 spill and 2 CTA/CU.
        if ((source_file.endswith('/kda/kda_prefill_v4_wdra.hip')
                or source_file.endswith('/kda/kda_prefill_v4_wdra.cu'))
                and cuda_post_cflags and '--offload-arch=gfx946' in cuda_post_cflags):
            local_flags = ['-O2' if f == '-O3' else f for f in cuda_post_cflags]
            if not any('vgpr-greedy-alloc-mode' in f for f in local_flags):
                local_flags.append('-mllvm=-vgpr-greedy-alloc-mode=local-wave')
            build.append('  cuda_post_cflags = ' + ' '.join(local_flags))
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

        def append_std17_if_no_std_present(cflags) -> None:
            cpp_format_prefix = '/{}:' if self.compiler.compiler_type == 'msvc' else '-{}='
            cpp_flag_prefix = cpp_format_prefix.format('std')
            cpp_flag = cpp_flag_prefix + 'c++17'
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
            
            marlin_w4a16_dir = os.path.abspath('./csrc/marlinw4a16/')
            marlin_w4a8_dir = os.path.abspath('./csrc/marlinw4a8/')
            marlin_w4fp8_dir = os.path.abspath('./csrc/marlinw4fp8/')  # 如果也需要特殊处理

            marlin_w4a16_sources = []
            marlin_w4a8_sources = []
            marlin_w4fp8_sources = []
            other_sources = []

            for s in sources:
                abs_path = os.path.abspath(s)
                if abs_path.startswith(marlin_w4a16_dir):
                    marlin_w4a16_sources.append(s)
                elif abs_path.startswith(marlin_w4a8_dir):
                    marlin_w4a8_sources.append(s)
                elif abs_path.startswith(marlin_w4fp8_dir):
                    marlin_w4fp8_sources.append(s)
                else:
                    other_sources.append(s)
            
            marlin_w4a16_objects = [obj for src, obj in zip(sources, objects) if src in marlin_w4a16_sources]
            marlin_w4a8_objects = [obj for src, obj in zip(sources, objects) if src in marlin_w4a8_sources]
            marlin_w4fp8_objects = [obj for src, obj in zip(sources, objects) if src in marlin_w4fp8_sources]
            other_objects = [obj for src, obj in zip(sources, objects) if src in other_sources]
            
            with_cuda = any(map(_is_cuda_file, sources))
            
            # compile other
            if other_sources:
                if isinstance(extra_postargs, dict):
                    post_cflags = extra_postargs['cxx']
                else:
                    post_cflags = list(extra_postargs)
                if IS_HIP_EXTENSION:
                    post_cflags = COMMON_HIP_FLAGS + post_cflags
                append_std17_if_no_std_present(post_cflags)
                
                cuda_post_cflags = None
                if with_cuda:
                    if isinstance(extra_postargs, dict):
                        cuda_post_cflags = extra_postargs['nvcc']
                    else:
                        cuda_post_cflags = list(extra_postargs)
                    if IS_HIP_EXTENSION:
                        cuda_post_cflags = cuda_post_cflags + _get_rocm_arch_flags(cuda_post_cflags)
                        cuda_post_cflags = COMMON_HIP_FLAGS + COMMON_AICC_FLAGS + cuda_post_cflags
                    append_std17_if_no_std_present(cuda_post_cflags)
                    cuda_cflags = [shlex.quote(f) for f in common_cflags]
                    cuda_post_cflags = [shlex.quote(f) for f in cuda_post_cflags]
                
                _write_ninja_file_and_compile_objects(
                    sources=other_sources, 
                    objects=other_objects,
                    cflags=[shlex.quote(f) for f in extra_cc_cflags + common_cflags],
                    post_cflags=[shlex.quote(f) for f in post_cflags],
                    cuda_cflags=cuda_cflags if with_cuda else None,
                    cuda_post_cflags=cuda_post_cflags if with_cuda else None,
                    build_directory=output_dir,
                    verbose=True,
                    with_cuda=with_cuda
                )
            
            # compile w4a16
            if marlin_w4a16_sources:
                marlin_cxx_flags = ['-O3', '-w']
                marlin_nvcc_flags = ['-O3', '-w']
                if IS_HIP_EXTENSION:
                    marlin_cxx_flags = COMMON_HIP_FLAGS + marlin_cxx_flags
                append_std17_if_no_std_present(marlin_cxx_flags)

                marlin_cuda_cflags = None
                marlin_cuda_post_cflags = None
                if with_cuda:
                    marlin_cuda_cflags = [shlex.quote(f) for f in common_cflags]
                    marlin_cuda_post_cflags = list(marlin_nvcc_flags)
                    if IS_HIP_EXTENSION:
                        marlin_cuda_post_cflags += _get_rocm_arch_flags_marlin_w4a16(marlin_cuda_post_cflags)
                        marlin_cuda_post_cflags = COMMON_HIP_FLAGS + COMMON_AICC_FLAGS + marlin_cuda_post_cflags
                    append_std17_if_no_std_present(marlin_cuda_post_cflags)
                    marlin_cuda_post_cflags = [shlex.quote(f) for f in marlin_cuda_post_cflags]

                _write_ninja_file_and_compile_objects(
                    sources=marlin_w4a16_sources,
                    objects=marlin_w4a16_objects,
                    cflags=[shlex.quote(f) for f in extra_cc_cflags + common_cflags],
                    post_cflags=[shlex.quote(f) for f in marlin_cxx_flags],
                    cuda_cflags=marlin_cuda_cflags,
                    cuda_post_cflags=marlin_cuda_post_cflags,
                    build_directory=output_dir,
                    verbose=True,
                    with_cuda=with_cuda
                )
            # compile w4a8
            if marlin_w4a8_sources:
                marlin_cxx_flags = ['-O3', '-w']
                marlin_nvcc_flags = ['-O3', '-w']
                if IS_HIP_EXTENSION:
                    marlin_cxx_flags = COMMON_HIP_FLAGS + marlin_cxx_flags
                append_std17_if_no_std_present(marlin_cxx_flags)

                marlin_cuda_cflags = None
                marlin_cuda_post_cflags = None
                if with_cuda:
                    marlin_cuda_cflags = [shlex.quote(f) for f in common_cflags]
                    marlin_cuda_post_cflags = list(marlin_nvcc_flags)
                    if IS_HIP_EXTENSION:
                        marlin_cuda_post_cflags += _get_rocm_arch_flags_marlin_w4a8(marlin_cuda_post_cflags)
                        marlin_cuda_post_cflags = COMMON_HIP_FLAGS + COMMON_AICC_FLAGS + marlin_cuda_post_cflags
                    append_std17_if_no_std_present(marlin_cuda_post_cflags)
                    marlin_cuda_post_cflags = [shlex.quote(f) for f in marlin_cuda_post_cflags]

                _write_ninja_file_and_compile_objects(
                    sources=marlin_w4a8_sources,
                    objects=marlin_w4a8_objects,
                    cflags=[shlex.quote(f) for f in extra_cc_cflags + common_cflags],
                    post_cflags=[shlex.quote(f) for f in marlin_cxx_flags],
                    cuda_cflags=marlin_cuda_cflags,
                    cuda_post_cflags=marlin_cuda_post_cflags,
                    build_directory=output_dir,
                    verbose=True,
                    with_cuda=with_cuda
                )
            # compile w4fp8
            if marlin_w4fp8_sources:
                marlin_cxx_flags = ['-O3', '-w']
                marlin_nvcc_flags = ['-O3', '-w']
                if IS_HIP_EXTENSION:
                    marlin_cxx_flags = COMMON_HIP_FLAGS + marlin_cxx_flags
                append_std17_if_no_std_present(marlin_cxx_flags)

                marlin_cuda_cflags = None
                marlin_cuda_post_cflags = None
                if with_cuda:
                    marlin_cuda_cflags = [shlex.quote(f) for f in common_cflags]
                    marlin_cuda_post_cflags = list(marlin_nvcc_flags)
                    if IS_HIP_EXTENSION:
                        marlin_cuda_post_cflags += _get_rocm_arch_flags_marlin_w4a8(marlin_cuda_post_cflags)
                        marlin_cuda_post_cflags = COMMON_HIP_FLAGS + COMMON_AICC_FLAGS + marlin_cuda_post_cflags
                    append_std17_if_no_std_present(marlin_cuda_post_cflags)
                    marlin_cuda_post_cflags = [shlex.quote(f) for f in marlin_cuda_post_cflags]

                _write_ninja_file_and_compile_objects(
                    sources=marlin_w4fp8_sources,
                    objects=marlin_w4fp8_objects,
                    cflags=[shlex.quote(f) for f in extra_cc_cflags + common_cflags],
                    post_cflags=[shlex.quote(f) for f in marlin_cxx_flags],
                    cuda_cflags=marlin_cuda_cflags,
                    cuda_post_cflags=marlin_cuda_post_cflags,
                    build_directory=output_dir,
                    verbose=True,
                    with_cuda=with_cuda
                )
            
            return other_objects + marlin_w4a16_objects + marlin_w4a8_objects + marlin_w4fp8_objects

        self.compiler.compile = unix_wrap_ninja_compile
        build_ext.build_extensions(self)

def torch_version_over110():
    version=torch.__version__.split('.')
    return int(version[0])*100+int(version[1])>110

def torch_version_over2120():
    version=torch.__version__.split('.')
    return int(version[0])*100+int(version[1])>=212


def _has_multidie_block_launch(rocm_home):
    if not torch.version.hip or not rocm_home:
        return False
    hipcc = os.path.join(rocm_home, "bin", "hipcc")
    source = """
#include <hip/hip_runtime.h>
int main() {
    hipLaunchMultiDieConfig config{};
    config.blockMode.mode = hipDispatchBlockMode;
    config.blockMode.dieMask = hipDieAll;
    int xccs = 0;
    if (hipDeviceGetAttribute(&xccs, hipDeviceAttributeNumberOfXccs, 0) != hipSuccess)
        return 1;
    return hipLaunchKernelMultiDie(nullptr, dim3(1), dim3(1), nullptr, 0, nullptr, &config);
}
"""
    with tempfile.TemporaryDirectory(prefix="lightop-multidie-") as tmp:
        probe = os.path.join(tmp, "probe.cpp")
        with open(probe, "w", encoding="utf-8") as f:
            f.write(source)
        try:
            result = subprocess.run(
                [hipcc, "-std=c++17", probe, "-o", os.path.join(tmp, "probe")],
                capture_output=True, check=False,
            )
        except OSError:
            return False
    return result.returncode == 0


def get_extensions():
    extensions = []
    include_dirs = []
    define_macros = []

    # 全局默认编译选项
    extra_compile_args = {'cxx': ['-O3','-ldl', '-lrocblas','-w'], 'nvcc': ['-O3','-ldl', '-lrocblas','-w','-mllvm=-support-512-vgprs=true', '-DHIP_ENABLE_WARP_SYNC_BUILTINS','-fclang-abi-compat=17']}
    if torch_version_over110():
        extra_compile_args['nvcc'].append('-DTORCH_VERSION_OVER_110')
    if torch_version >= 290:
        extra_compile_args['nvcc'].append('-DTORCH_VERSION_OVER_290')
    if torch_version_over2120():
        extra_compile_args['nvcc'].append('-DTORCH_VERSION_OVER_2120')
    op_files = glob.glob('./csrc/*.cu') + glob.glob('./csrc/*.cpp') + \
               glob.glob('./csrc/topk/*.cu') + \
               glob.glob('./csrc/lmslimquant_native/*.cpp') + \
               glob.glob('./csrc/lmslimquant_native/smoothquant/*.cpp') + \
               glob.glob('./csrc/lmslimquant_native/quant_kernels/torch_bridge/*.cu') + \
               glob.glob('./csrc/lmslimquant_native/quant_kernels/gptq/*.cu') + \
               glob.glob('./csrc/lmslimquant_native/quant_kernels/awq/kernels/*.cu') + \
               glob.glob('./csrc/layernorm/*.cu') + glob.glob('./csrc/loss/*.cu') + \
               glob.glob('./csrc/scaledmask/*.cu') + glob.glob('./csrc/groupnorm/*.cu') + \
               glob.glob('./csrc/rmsnorm/*.cu') + glob.glob('./csrc/batchnorm/*.cu') + \
               glob.glob('./csrc/grid_sample/*.cu') + \
               glob.glob('./csrc/softmax/*.cu') + \
               glob.glob('./csrc/moew8a8/*.cu') + glob.glob('./csrc/asm_cu/*.cu') + glob.glob('./csrc/moew16a16/*.cu') + \
               glob.glob('./csrc/moew4a8/*.cu') + glob.glob('./csrc/marlinw4a16/*.cu')+ glob.glob('./csrc/marlinw4a8/*.cu') +\
               glob.glob('./csrc/marlinw4fp8/*.cu') +\
               glob.glob('./csrc/blockwise_scaling/*.cu') + glob.glob('./csrc/storeKvcache/*.cu') + glob.glob('./csrc/concat/*.cu') +\
               glob.glob('./csrc/mqa_logits/*.cu') + glob.glob('./csrc/mqa_logits/beta/**/*.cu', recursive=True) + glob.glob('./csrc/paged_mqa_logits/*.cu') + \
               glob.glob('./csrc/fp8_fp4_mqa_logits/*.cu') + \
               glob.glob('./csrc/sparse_page_mqa/*.cu') + glob.glob('./csrc/index_k_int8_dequant/*.cu') + \
               glob.glob('./csrc/bmm_scale/*.cu') + glob.glob('./csrc/mla/*.cu') + \
               glob.glob('./csrc/polyfill/*.cu') + glob.glob('./csrc/awq_w4a16_gemm/*.cu') + \
               glob.glob('./csrc/sampling/*.cu') + glob.glob('./csrc/cp_output/*.cu') + \
               glob.glob('./csrc/kda/*.cu')

    extension = CUDAExtension
    # 添加marlinw4a16目录的包含路径
    include_dirs.append(os.path.abspath('./csrc/'))
    include_dirs.append(os.path.abspath('./csrc/marlinw4a16/'))  # 新增marlinw4a16的include路径
    include_dirs.append(os.path.abspath('./csrc/marlinw4a8/'))  # 新增marlinw4a8的include路径
    include_dirs.append(os.path.abspath('./csrc/marlinw4fp8/'))  # 新增marlinw4a8的include路径
    include_dirs.append(os.path.abspath('./csrc/layernorm/'))
    include_dirs.append(os.path.abspath('./csrc/groupnorm/'))
    include_dirs.append(os.path.abspath('./csrc/rmsnorm/'))
    include_dirs.append(os.path.abspath('./csrc/grid_sample/'))
    include_dirs.append(os.path.abspath('./csrc/batchnorm/'))
    include_dirs.append(os.path.abspath('./csrc/loss/'))
    include_dirs.append(os.path.abspath('./csrc/scaledmask/'))
    include_dirs.append(os.path.abspath('./csrc/softmax/'))
    include_dirs.append(os.path.abspath('./csrc/moew8a8/'))
    include_dirs.append(os.path.abspath('./csrc/storeKvcache/'))
    include_dirs.append(os.path.abspath('./csrc/storeKvcache/attention/'))
    include_dirs.append(os.path.abspath('./csrc/moew4a8/'))
    include_dirs.append(os.path.abspath('./csrc/moew16a16/'))
    include_dirs.append(os.path.abspath('./csrc/blockwise_scaling/'))
    include_dirs.append(os.path.abspath('./csrc/concat/'))
    include_dirs.append(os.path.abspath('./csrc/paged_mqa_logits/'))
    include_dirs.append(os.path.abspath('./csrc/sparse_page_mqa/'))
    include_dirs.append(os.path.abspath('./csrc/index_k_int8_dequant/'))
    include_dirs.append(os.path.abspath('./csrc/bmm_scale/'))
    include_dirs.append(os.path.abspath('./csrc/awq_w4a16_gemm/'))
    include_dirs.append(os.path.abspath('./csrc/sampling/'))
    include_dirs.append(os.path.abspath('./csrc/kda/'))
    rocm_home=_find_rocm_home()
    if torch.version.hip:
        multidie_source = ("multidie_launch_api.hip" if _has_multidie_block_launch(rocm_home)
                           else "multidie_launch_compat.hip")
        op_files.append(os.path.join("csrc", multidie_source))
    include_dirs.append(rocm_home+'/hiprand/include')
    include_dirs.append(rocm_home+'/rocrand/include')
    include_dirs.append(os.path.abspath('./csrc/mqa_logits/'))
    
    # 核心库：lightop.op
    ext_ops = extension(
        name="lightop.op",
        sources=op_files,
        include_dirs=include_dirs,
        libraries=['rocblas', 'hipblas', 'hipblaslt'],
        library_dirs=[os.path.join(rocm_home, 'lib')],
        define_macros=define_macros,
        extra_compile_args=extra_compile_args)

    extensions.append(ext_ops)
    extensions.append(extension(
        name="lightop._router_gemm",
        sources=["./csrc/router/router_gemm.cu"],
        extra_compile_args={"nvcc": ["-O3", "-fclang-abi-compat=17"]},
    ))
    if any(flag in ("--offload-arch=gfx938", "--offload-arch=gfx946")
           for flag in _get_rocm_arch_flags()):
        topk_flags = ["-O3", "-fclang-abi-compat=17"]
        if "--offload-arch=gfx946" in _get_rocm_arch_flags():
            topk_flags.append("-mllvm=-hcu-clear-ebarrier-slots-on-entry=false")
        extensions.append(extension(
            name="lightop._topk_mla",
            sources=["./csrc/topk_mla/decode.cu"],
            extra_compile_args={"nvcc": topk_flags},
        ))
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
    url=get_git_repository(),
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
