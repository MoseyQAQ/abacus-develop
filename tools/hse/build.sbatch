#!/bin/bash
#SBATCH --job-name=hse-build
#SBATCH --partition=4V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=../slurm-log/slurm-%j.out
#SBATCH --gpus-per-node=4
#SBATCH --qos=rush-gpu
# 从仓库根目录提交 sbatch tools/hse/build.sbatch，使用当前工作树（含未提交的更改）。
# ABACUS 基线 db18108e6edb8576eaa6ce23c1baae1ad9717ec5。系统模块提供 DDLA 动态库。
set -eo pipefail
export PATH=/usr/bin:/bin LD_LIBRARY_PATH='' LD_PRELOAD=''
source /etc/profile.d/lmod.sh
module purge
module load cmake/3.31.6 abacus/3.11.0-beta15-auto
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -u
repo=$SLURM_SUBMIT_DIR
root=$repo/tools/hse
variant=${1:-opt}
baseline=db18108e6edb8576eaa6ce23c1baae1ad9717ec5
ref=/opt/apps/abacus/abacus-develop-3.9.0.26_nvhpc263gnu/toolchain/install
cache=$HOME/.cache/abacus-hse
mkdir -p "$cache"
dir=$(mktemp -d "/tmp/abacus-${SLURM_JOB_ID}.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT
cd "$dir"

# 只在本地缺失时下载精确版本的头文件，解包前校验内容。
extract_dependency() {
    local name="$1" repo="$2" revision="$3" sha="$4"
    local archive="$cache/$name.tgz"
    if [[ ! -f "$archive" ]]; then
        curl -fLsS --retry 3 "https://codeload.github.com/$repo/tar.gz/$revision" -o "$name.tgz"
        echo "$sha  $name.tgz" | sha256sum -c -
        cp "$name.tgz" "$archive"
    fi
    echo "$sha  $archive" | sha256sum -c -
    mkdir "$name"
    tar xzf "$archive" -C "$name" --strip-components=1
}
extract_dependency LibRI abacusmodeling/LibRI 589f6f8c6df3916575a1ba41e840de919d40d345 \
    da1c47ee9bd7404d9819fbf00c44f64b6da5594f8779cf8b3a1f4ccfc2b51097
extract_dependency LibDDLA userchba/LibDDLA 0a65e570d3d3bc70e4d53a7e992b2de60abc884c \
    ef872aa94a4ca7733d51e85b8f2ba4becd0536eafb92629b99246ba945b2b63d

mkdir abacus
libcomm_dir="$ref/LibComm-master"
case "$variant" in
    opt|check|probe)
        # 此版 LibRI 的部分头文件使用 CRLF，仓库补丁统一使用 LF。
        sed -i 's/\r$//' LibRI/include/RI/physics/Exx.hpp LibRI/include/RI/comm/mix/Communicate_Tensors_Map_Judge.h \
            LibRI/include/RI/ri/Data_Pack.h LibRI/include/RI/ri/LRI-set.hpp LibRI/include/RI/ri/LRI.hpp
        patch --fuzz=0 -p1 -d LibRI < "$root/LibRI.patch"
        tar -C "$repo" -cf - CMakeLists.txt cmake source | tar -xf - -C abacus
        if [[ "$variant" == probe ]]; then
            # 仅在节点临时目录中添加计时，不更改常规构建及共享依赖。
            mkdir LibComm
            cp -r "$libcomm_dir/include" LibComm/
            libcomm_dir="$dir/LibComm"
            sed -i 's/\r$//' LibComm/include/Comm/{Comm_Assemble/Comm_Assemble,Comm_Trans/Comm_Trans}.hpp \
                LibRI/include/RI/{ri/gpu/GPU_Data_Output.h,physics/Exx_Post_2D.hpp}
        fi
        ;;
    develop)
        git -C "$repo" archive "$baseline" CMakeLists.txt cmake source | tar -xf - -C abacus
        ;;
    *) echo "Unknown build variant $variant" >&2; exit 2 ;;
esac
cmake -G Ninja -S "$ref/cereal-master" -B cereal-build -DJUST_INSTALL_CEREAL=ON -DCMAKE_INSTALL_PREFIX="$dir/deps"
cmake --install cereal-build > /dev/null
cmake -G Ninja -S LibDDLA -B ddla-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON -DDDLA_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_INSTALL_PREFIX="$dir/deps"
cp -d "$ABACUS_ROOT"/dependencies/ddla/lib/libddla.so* ddla-build/src/
cmake --install ddla-build > /dev/null
# 小规模的 CPU/GPU 逐元素检查也可单独提交 sbatch --qos=rush-1o2gpu --gpus-per-node=1 tools/hse/build.sbatch check。
if [[ "$variant" == check ]]; then
    nvcc -std=c++14 -arch=sm_70 -O2 -c abacus/source/source_lcao/module_ri/exx_tiles.cu -o exx_tiles.o
    mpicxx -std=c++14 -O2 -fopenmp -D__CUDA -D__DDLA_RI -D__GPU_RI -D__MPI -D__EXX -D__LCAO \
        -ffunction-sections -fdata-sections -Wl,--gc-sections -Iabacus/source -Iabacus/source/source_base/module_container -I/opt/devtools/fftw/fftw-3.3.10/include \
        -ILibRI/include -I"$ref/LibComm-master/include" -Ideps/include \
        -I/opt/devtools/nvidia/cuda-12.9.1/targets/x86_64-linux/include \
        abacus/source/source_base/module_external/blas_connector_{matrix,base}.cpp "$root/benchmark/test_exx.cpp" exx_tiles.o \
        -L/opt/devtools/nvidia/cuda-12.9.1/targets/x86_64-linux/lib -lcublas -lcudart -Ldeps/lib -lddla \
        -L/opt/devtools/saiblas/2603-gnu-avx512/lib -lopenblas -o test_exx
    # 单进程也由 MPI 启动器管理，避免直接启动留下 OpenMPI 共享内存文件。
    export SLURM_EXPORT_ENV=ALL OMP_NUM_THREADS=1
    export OMPI_MCA_plm_slurm_args=--external-launcher PRTE_MCA_plm_slurm_args=--external-launcher
    mpirun -np 1 -x CUDA_VISIBLE_DEVICES --map-by ppr:1:node:pe=4 --bind-to core ./test_exx
    if [[ $SLURM_NTASKS != 1 ]]; then
        [[ $SLURM_NTASKS =~ ^(2|4|8)$ && $SLURM_GPUS_ON_NODE == "$SLURM_NTASKS" ]] || exit 2
        source /opt/sai/runtime/mps_mapping.d/${SLURM_JOB_PARTITION}.bash
        mpirun -np "$SLURM_NTASKS" -x CUDA_VISIBLE_DEVICES --map-by "$MAP_OPT" --bind-to core ./test_exx
    fi
    exit
fi

cmake -G Ninja -S abacus -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_FLAGS_RELEASE='-O3 -DNDEBUG -march=x86-64-v3 -mtune=generic' \
    -DENABLE_NATIVE_OPTIMIZATION=OFF -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DUSE_CUDA=ON -DUSE_CUDA_MPI=ON \
    -DENABLE_LCAO=ON -DENABLE_ELPA=ON -DENABLE_LIBXC=ON -DENABLE_LIBXC_CUDA=ON -DCOMMIT_INFO=OFF \
    -DENABLE_LIBRI=ON -DENABLE_LIBRI_GPU=ON -DLIBRI_DIR="$dir/LibRI" -DLIBCOMM_DIR="$libcomm_dir" \
    -DDDLA_ROOT="$dir/deps" -DCMAKE_PREFIX_PATH="$dir/deps"
# CMake 单独检查 LibRI 接口时不带 ABACUS 源码路径。
if [[ "$variant" == probe ]]; then
    cp "$root/probe.h" abacus/source/source_base/hse_probe.h
    patch --fuzz=0 -p1 < "$root/probe.patch"
fi
ninja -C build -j28 abacus_std_gpu
build/abacus_std_gpu --version
cp build/abacus_std_gpu "$cache/abacus-$variant.$SLURM_JOB_ID"
mv "$cache/abacus-$variant.$SLURM_JOB_ID" "$cache/abacus-$variant"
sha256sum "$cache/abacus-$variant"
