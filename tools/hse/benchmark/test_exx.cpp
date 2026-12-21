// 用 LibRI 的原始单进程 CPU 实现验证一张或两张卡上的非对称周期张量。
// 导数和原矩阵有不同的稀疏分布，且部分 D 只参与最终的点积。
// 小矩阵也强制逐行上传，覆盖显存分批路径。
#define RI_TEST_EXX_STREAM
#include "source_lcao/module_ri/exx_tiles.h"
#include "source_lcao/module_ri/exx_lri_detail.h"
#include "source_hsolver/overlap_cache.h"
#include "source_lcao/module_ri/lri_cv_tools.h"
#include "source_lcao/module_ri/ri_2d_comm.h"
#include <RI/physics/Exx.h>
#include "source_lcao/module_ri/exx_fold.h"
#include "source_lcao/module_ri/real_exchange.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>

using Scalar = std::complex<double>;
using Tensor = RI::Tensor<Scalar>;
using Exchange = RI::Exx<int, int, 3, Scalar>;
using Map = std::map<int, std::map<Exchange::TAC, Tensor>>;

// 独立按轨道求和，检验第二个对角项以及 dV 的系数。R=-1 与 -1
// 相加时必须折回 +1。稀疏例仅一个 k 行有 D，触发逐块回退。
void check_diagonal_columns()
{
    using Engine = RI::GPU_Data::SparseExx<int,Exchange::TC,double>;
    using Blocks = Engine::Blocks;
    using Mat = Engine::Mat;
    const Exchange::TC period{3,1,1};
    RI::GPU_Backend::Context device(MPI_COMM_WORLD);
    const auto queue = device.queue();
    Engine::Reach cache;
    const auto tensor = [](RI::Shape_Vector shape, int shift) {
        Mat t(shape);
        for (std::size_t n=0; n<t.data->size(); ++n) t.ptr()[n] = std::sin(shift+0.7*n);
        return t;
    };
    const auto orbitals = [](int a) { return std::size_t(2 + a%2); };
    const auto fold = [](int r) { return (r+4)%3-1; };
    for (bool sparse : {false,true})
    {
        Blocks left, right, v, d, h, dv;
        const int j = sparse ? 0 : 1;
        const Engine::Key ij{j,{-1,0,0}};
        for (int k=0; k<8; ++k)
        {
            left[0][{k,{-1,0,0}}] = tensor({2,3,orbitals(k)},k);
            right[k]; // 也保留空行
            if (sparse && k) continue;
            for (int l=0; l<2; ++l)
                for (int r=-1; r<=1; ++r)
                    d[k][{l,{r,0,0}}] = tensor({orbitals(k),orbitals(l)},3*k+l+r);
        }
        v[0][ij] = tensor({3,2},4);
        for (int l=0; l<2; ++l)
            for (int r=-1; r<=0; ++r)
                right[j][{l,{r,0,0}}] = tensor({orbitals(j),2,orbitals(l)},5+l+r);
        RI::GPU_Data::TensorBuffer<double> data(queue);
        for (const Blocks* blocks : {&left,&right,&v,&d}) data.append(*blocks);
        data.upload();
        const Engine engine{period,queue,data,left,right,v,d,h,1.0};
        const auto* columns = engine.prepare_columns(cache);
        if (!columns || !columns->contains(0,{1,{1,0,0}}) || columns->contains(0,{1,{0,0,0}}))
            throw std::runtime_error("Unexpected reachable columns");
        Engine::Product m;
        engine.build_il_from_k(0,left.at(0),v.at(0),m,columns);
        if (!m.totalSize || bool(m.d_array_1)!=sparse)
            throw std::runtime_error("Wrong intermediate panel selection");
        if (m.h_array_1.size() != (sparse ? 4u : 0u))
            throw std::runtime_error("Unexpected per-product pointer list");
        // 与原集合路径核对列次序、偏移和中间量，包括只出现一次的列。
        Engine::Product original;
        engine.build_il_from_k(0,left.at(0),v.at(0),original,nullptr);
        if (original.totalSize != m.totalSize || original.ptrList.at(0).size()!=m.ptrList.at(0).size())
            throw std::runtime_error("Intermediate column count changed");
        for (const auto& item : original.ptrList.at(0))
            if (item.second.pos!=m.ptrList.at(0).at(item.first).pos)
                throw std::runtime_error("Intermediate column offset changed");
        std::vector<double> base(m.totalSize), actual(m.totalSize);
        RI::GPU_Backend::download(m.totalSize,original.d_data,base.data(),queue);
        RI::GPU_Backend::download(m.totalSize,m.d_data,actual.data(),queue);
        RI::GPU_Backend::sync(queue);
        for (std::size_t n=0; n<m.totalSize; ++n)
            if (!(std::abs(base[n]-actual[n]) < 1e-12))
                throw std::runtime_error("Intermediate column value changed");
        Engine::Result out, grad;
        engine.finish_ij(0,v.at(0),m,out);
        out.download(h,queue,1.0);
        engine.diagonal_v(0,v.at(0),m,d,grad);
        grad.download(dv,queue,1.0);
        Mat ref_h({2,orbitals(j)}), ref_v({3,2});
        for (const auto& ik : left.at(0))
        {
            const int k = ik.first.first;
            if (!d.count(k)) continue;
            for (const auto& jl : right.at(j))
            {
                const int l = jl.first.first;
                const int r = fold(fold(ij.second[0]+jl.first.second[0])-ik.first.second[0]);
                const Mat& density = d.at(k).at({l,{r,0,0}});
                for (std::size_t a=0; a<2; ++a)
                    for (std::size_t b=0; b<orbitals(j); ++b)
                        for (std::size_t p=0; p<3; ++p)
                            for (std::size_t q=0; q<2; ++q)
                                for (std::size_t u=0; u<orbitals(k); ++u)
                                    for (std::size_t w=0; w<orbitals(l); ++w)
                                    {
                                        const double x = ik.second(a,p,u)*jl.second(b,q,w)*density(u,w);
                                        ref_h(a,b) += x*v.at(0).at(ij)(p,q);
                                        ref_v(p,q) += x*d.at(0).at(ij)(a,b);
                                    }
            }
        }
        const auto compare = [&](const Mat& ref, const Blocks& result) {
            const Mat& value = result.at(0).at(ij);
            if (result.size()!=1 || result.at(0).size()!=1 || !RI::same_shape(ref,value))
                throw std::runtime_error("Unexpected diagonal result layout");
            for (std::size_t n=0; n<ref.data->size(); ++n)
                if (!(std::abs(ref.ptr()[n]-value.ptr()[n]) < 1e-11))
                    throw std::runtime_error("Incorrect diagonal contraction");
        };
        compare(ref_h,h);
        compare(ref_v,dv);

        // 仅构造尺寸描述，不为超限面板分配显存。
        Engine::Product huge;
        huge.insert_1st(0,ij,{(96ul<<20)/sizeof(double),2,3});
        Engine::Result unused;
        if (engine.panel_product(0,left.at(0),huge,unused,d,Engine::Target::intermediate))
            throw std::runtime_error("Oversized panel accepted");
        Blocks empty;
        for (int turn=0; turn<260; ++turn)
        {
            const Blocks& interaction = turn%2 ? v : empty;
            const Engine variant{period,queue,data,left,right,interaction,d,h,1.0};
            if (!variant.prepare_columns(cache) || cache.contains(0,{1,{1,0,0}})!=bool(turn%2))
                throw std::runtime_error("Stale support after interaction change");
        }
    }
    std::cout << "diag2 and dV reference checks passed" << std::endl;
}

// 强制逐行上传。某一端完全没有交叉项时，末次对角仍需要完整 Ct。
void check_orientations()
{
    using Engine = RI::GPU_Data::SparseExx<int,Exchange::TC,double>;
    using Blocks = Engine::Blocks;
    RI::GPU_Backend::Context device(MPI_COMM_WORLD);
    const auto queue = device.queue();
    const int rank = RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD);
    Blocks c, v, dv;
    for (int i=0; i<5; ++i)
    {
        Engine::Mat t({3,2,3});
        for (std::size_t n=0; n<t.data->size(); ++n) t.ptr()[n] = i*100+n;
        c[i][{i,{0,0,0}}] = t;
        if (!rank && !(i%2)) v[i] = c[i];
        if (i%2) dv[i] = c[i];
    }
    const Blocks ct = RI::LRI_Cal_Aux::cal_Ds_transpose(c);
    using Buffer = RI::GPU_Data::TensorBuffer<double>;
    const auto verify = [&](const Buffer& data,const Blocks& blocks) {
        for (const auto& row : blocks)
            for (const auto& item : row.second)
            {
                const auto& t = item.second;
                std::vector<double> host(t.data->size());
                RI::GPU_Backend::download(host.size(),data(t),host.data(),queue);
                RI::GPU_Backend::sync(queue);
                if (!std::equal(host.begin(),host.end(),t.ptr()))
                    throw std::runtime_error("Staged tensor changed");
            }
    };
    for (const Blocks* support : {&v,&dv})
    {
        std::set<int> seen;
        RI::GPU_Data::with_orientations<double>(queue,c,ct,*support,{},
            [&](const Buffer& data){ verify(data,c); },
            [&](const Buffer& data,const Blocks& rows){
                if (rows.size()!=1 || !support->count(rows.begin()->first) ||
                    !seen.insert(rows.begin()->first).second)
                    throw std::runtime_error("Incorrect mixed batch");
                verify(data,c);
                verify(data,rows);
            },
            [&](const Buffer& data){ verify(data,ct); });
        if (seen.size()!=support->size()) throw std::runtime_error("Missing mixed row");
    }
}

void check_screening()
{
    Tensor block({2,2});
    block.ptr()[2] = Scalar(3,4);
    const RI::MaxBlockFilter<Scalar> filter;
    for (const double threshold : {-1.0, 0.0, std::nextafter(5.0,0.0), 5.0, 10.0})
    {
        for (const double weight : {-2.0, 0.0, 1.0, 3.0})
        {
            const Tensor weighted = block * Scalar(weight);
            const bool reference = weighted.norm(std::numeric_limits<double>::max()) > threshold;
            if (filter(weighted,threshold) != reference || filter.weighted(block,weight,threshold) != reference)
            {
                throw std::runtime_error("Weighted EXX screening mismatch");
            }
        }
    }
}

double require_same_blocks(const Map& expected, const Map& actual, double tolerance = 0)
{
    double max_error = 0;
    if (expected.size() != actual.size()) throw std::runtime_error("Row count changed");
    for (const auto& row : expected)
    {
        const auto& found = actual.at(row.first);
        if (found.size() != row.second.size()) throw std::runtime_error("Key count changed");
        for (const auto& item : row.second)
        {
            const Tensor& t = found.at(item.first);
            if (!RI::same_shape(item.second,t)) throw std::runtime_error("Block shape changed");
            for (std::size_t n = 0; n < t.data->size(); ++n)
            {
                const double delta = std::abs(item.second.ptr()[n]-t.ptr()[n]);
                if (!(delta <= tolerance))
                {
                    const auto& key = item.first;
                    std::cerr << "rank=" << RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD)
                              << " block=" << row.first << "," << key.first
                              << " cell=" << key.second[0] << "," << key.second[1] << "," << key.second[2]
                              << " index=" << n << " delta=" << delta << " tolerance=" << tolerance << std::endl;
                    throw std::runtime_error("Block value changed");
                }
                max_error = std::max(max_error,delta);
            }
        }
    }
    return max_error;
}

// 这里使用完整的、已归约的 D。边界等于阈值时必须舍弃，完整 D 不能被改写。
void check_local_density()
{
    Exchange exx;
    exx.lri.mpi_comm = MPI_COMM_WORLD;
    Map full, expected;
    for (int i = 0; i < 16; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            const Exchange::TAC key{j,{0,0,0}};
            Tensor t({2,2});
            t.ptr()[0] = j == 0 ? 0.01 : std::nextafter(0.01, j == 1 && i != 0 ? 1.0 : 0.0);
            full[i][key] = t;
            if (j == 1 && i != 0) expected[i][key] = t.copy();
        }
    }
    const auto label = RI::Label::ab::a1b1;
    const std::map<std::string,double> options{{"flag_period",0},{"flag_comm",0},{"threshold_filter",0.01}};
    exx.lri.set_tensors_map2(full,{label},options,"test");
    const auto& pack = exx.lri.data_pool.at("test");
    require_same_blocks(expected,pack.Ds_ab);
    if (pack.index_Ds_ab != RI::RI_Tools::get_index(expected) || full.at(0).size() != 3)
        throw std::runtime_error("Density index mismatch");
    exx.lri.filter_funcs[label] = [](const Tensor&,double) { return true; };
    exx.lri.set_tensors_map2(full,{label},options,"custom");
    require_same_blocks(full,exx.lri.data_pool.at("custom").Ds_ab);
    RI::GPU_Data::SparseExx<int,Exchange::TC,double>::Blocks out;
    full.at(15).rbegin()->second.ptr()[3] = Scalar(0,1e-25);
    if (RI::GPU_Data::unpack_real(full,out) || !out.empty())
        throw std::runtime_error("Nonzero imaginary density accepted");
}

void check_density(Exchange& exx, int rank, const Map& density, bool real_density)
{
    // 各进程持有相同的键，轨道互补。再用同一元素上的多个非零贡献检查求和。
    const int ranks = RI::MPI_Wrapper::mpi_get_size(exx.mpi_comm);
    Map local;
    for (const auto& row : density)
        for (const auto& item : row.second)
        {
            Tensor t(item.second.shape);
            for (std::size_t i = rank; i < t.data->size(); i += ranks) t.ptr()[i] = item.second.ptr()[i];
            local[row.first][item.first] = std::move(t);
        }
    const std::vector<RI::Label::ab> labels{RI::Label::ab::a1b1, RI::Label::ab::a1b2,
                                             RI::Label::ab::a2b1, RI::Label::ab::a2b2};
    const auto verify = [&]() {
        const auto reference = exx.lri.parallel->comm_tensors_map2(labels,RI::RI_Tools::cal_period(local,exx.period));
        Map screened;
        for (const auto& row : reference)
            for (const auto& item : row.second)
                if (item.second.norm(std::numeric_limits<double>::max()) > 0.01)
                    screened[row.first][item.first] = item.second;
        exx.set_Ds(local,0.01);
        require_same_blocks(reference,exx.post_2D.saves.at("Ds_"));
        require_same_blocks(screened,exx.lri.data_pool.at("Ds_").Ds_ab);
    };
    verify();
    if (!real_density) return;
    auto& first = local.begin()->second.begin()->second;
    const Tensor saved = first.copy();
    const auto address = [&]() { return exx.post_2D.saves.at("Ds_").begin()->second.begin()->second.ptr(); };
    const Scalar* storage = address();
    first.ptr()[0] = 1.0/128;
    verify();
    if (storage != address()) throw std::runtime_error("Density storage was rebuilt");
    const auto all = [](int, const Exchange::TAC&) { return true; };
    Map output;
    if (rank == 1) first.ptr()[0] += Scalar(0,0.01);
    if (RI::RealBlock::reduce(exx.mpi_comm,local,output,2,exx.period,all))
        throw std::runtime_error("One complex rank must disable real reduction");
    verify();
    first = saved;
    const Exchange::TC wrong_period{3,rank+1,1};
    if (RI::RealBlock::reduce(exx.mpi_comm,local,output,2,wrong_period,all))
        throw std::runtime_error("Different layouts accepted");
    verify();
    require_same_blocks(density,exx.post_2D.saves.at("Ds_"));
}

void check_hamiltonian(int rank, int ranks)
{
    // 同键贡献恰好抵消、仅对端有值、要求的键缺失，以及输出布局改变。
    Map local;
    Map output;
    const Exchange::TAC common{1,{0,0,0}};
    local[0][common] = Tensor({2,3});
    local[0][common].ptr()[0] = rank == 0 ? -0.5*(ranks-1) : 0.5;
    Tensor& unique = local[rank][{0,{1,0,0}}];
    unique = Tensor({std::size_t(rank+2),2});
    unique.ptr()[1] = rank + 1;
    std::set<int> all;
    for (int i = 0; i < ranks; ++i) all.insert(i);
    const Exchange::TC period{3,1,1};
    const auto verify = [&](const std::set<int>& rows, const std::set<int>& cols, bool fast) {
        const Map reference = RI::Communicate_Tensors_Map_Judge::comm_map2_first(MPI_COMM_WORLD,local,rows,cols);
        const bool used = RI::RealBlock::distribute(MPI_COMM_WORLD,local,output,ranks,period,std::make_tuple(rows,cols));
        if (used != fast) throw std::runtime_error("Unexpected H distribution path");
        if (used)
        {
            require_same_blocks(reference,output);
            RI::RealBlock::RealMap real;
            if (!RI::GPU_Data::unpack_real(local,real))
                throw std::runtime_error("Cannot unpack real H");
            Map reduced;
            if (!RI::RealBlock::distribute(MPI_COMM_WORLD,real,reduced,ranks,period,std::make_tuple(rows,cols)))
                throw std::runtime_error("Real H reduction rejected");
            require_same_blocks(reference,reduced);
        }
    };
    verify(all,all,true);
    if (output.at(0).at(common).ptr()[0] != Scalar(0)) throw std::runtime_error("Nonzero cancelled H");
    verify({(rank+1)%ranks},all,true);
    verify(all,{rank},true);
    local.erase(rank);
    verify(all,all,true);
    if (rank == 0)
    {
        local[0][common] = Tensor({2,3});
        local[0][common].ptr()[1] = Scalar(0,1);
    }
    verify(all,all,false);
}

template<class Pack>
void check_views(const Map& expected, const Pack& pack, bool shared, bool coefficients)
{
    if (bool(pack.geometry_window) != shared) throw std::runtime_error("Wrong geometry storage");
    if (shared)
    {
        if (!pack.Ds_ab.empty() || pack.real_blocks.size() != expected.size())
            throw std::runtime_error("Private copy of shared geometry");
        for (const auto& row : expected)
            for (const auto& entry : row.second)
            {
                const auto& block = pack.real_blocks.at(row.first).at(entry.first);
                if (block.data) throw std::runtime_error("Geometry view owns a private array");
                if (!coefficients) continue;
                const auto& ct = pack.real_transpose.at(row.first).at(entry.first);
                const auto transposed = RI::LRI_Cal_Aux::tensor3_transpose(entry.second);
                if (ct.data || ct.storage_size() != transposed.data->size())
                    throw std::runtime_error("Invalid shared transpose");
                for (std::size_t n = 0; n < ct.storage_size(); ++n)
                    if (transposed.ptr()[n] != ct.read_ptr()[n]) throw std::runtime_error("Wrong Ct value");
            }
    }
    auto copy = pack;
    copy.materialize_blocks();
    if (copy.geometry_window) throw std::runtime_error("Geometry window retained after restore");
    require_same_blocks(expected,copy.Ds_ab);
}

// 从 LibRI 原始单 Γ 分区出发。检查四个收缩标签、重复初始化、通信集合和复数回退。
void check_gamma_layout(int rank, int ranks)
{
    using Label = RI::Label::Aab_Aab;
    using Kind = RI::GeometryRows::Kind;
    const int nat = ranks + 1;
    const Exchange::TC period{1,1,1};
    const std::array<Exchange::Tatom_pos,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
    std::map<int, Exchange::Tatom_pos> atoms;
    std::vector<int> indices;
    std::vector<Exchange::TAC> columns;
    Map c, v, d;
    for (int i = 0; i < nat; ++i)
    {
        atoms[i] = {double(i)/nat,0,0};
        indices.push_back(i);
        columns.push_back({i,{0,0,0}});
    }
    for (int i : indices)
        for (int j : indices)
        {
            Tensor t({2,2,2}), w({2,2}), x({2,2});
            t.ptr()[0] = (i+1)/32.0;
            t.ptr()[7] = (j+1)/64.0;
            w.ptr()[0] = (i+j+1)/32.0;
            w.ptr()[3] = 0.25;
            x.ptr()[0] = Scalar(0.25,(i-j)/64.0);
            x.ptr()[3] = 0.125;
            c[i][columns[j]] = t;
            v[i][columns[j]] = w;
            d[i][columns[j]] = x;
        }
    Exchange gpu;
    gpu.lri.cal_mode = RI::LRI_Cal_Mode::GPU;
    auto& lists = gpu.lri.parallel->list_A;
    for (int pass = 0; pass < 2; ++pass)
    {
        gpu.set_parallel(MPI_COMM_WORLD,atoms,lattice,period);
        if (RI::GeometryRows::complete(lists,nat,period) ||
            exx_ions::select_layout(gpu.lri,indices,rank != 0,true) ||
            RI::GeometryRows::complete(lists,nat,period))
            throw std::runtime_error("Gamma layout survived reset or bypassed rank veto");
        if (!exx_ions::select_layout(gpu.lri,indices,true,true) || lists.size()!=4)
            throw std::runtime_error("Gamma layout not installed");
        for (const auto& item : lists)
        {
            const auto& row = item.second;
            const bool split_b2 = item.first == Label::a01b01_a01b01 || item.first == Label::a01b01_a2b2;
            if (row.a01 != indices || row.a2 != columns || (split_b2 ? row.b01 : row.b2) != columns)
                throw std::runtime_error("Missing Gamma receive keys");
            std::vector<int> counts(nat);
            for (const auto& key : (split_b2 ? row.b2 : row.b01)) ++counts.at(key.first);
            RI::MPI_Wrapper::mpi_allreduce(counts.data(),nat,MPI_SUM,MPI_COMM_WORLD);
            for (int count : counts)
                if (count != 1) throw std::runtime_error("Overlapping or missing Gamma column");
        }
    }
    const auto local = [&](const Map& blocks) {
        Map result;
        for (int i = rank; i < nat; i += ranks) result[i] = blocks.at(i);
        return result;
    };
    using Block = RI::Label::ab;
    require_same_blocks(c,gpu.lri.parallel->comm_tensors_map2({Block::a,Block::b},local(c)));
    require_same_blocks(v,gpu.lri.parallel->comm_tensors_map2({Block::a0b0},local(v)));
    if (!RI::GeometryRows::install(gpu,local(c),0,Kind::C) || !RI::GeometryRows::install(gpu,local(v),0,Kind::V))
        throw std::runtime_error("Gamma geometry rejected");
    gpu.lri.data_pool.at("Cs_").split_centres = true;
    gpu.set_Ds(local(d),0);
    require_same_blocks(d,gpu.post_2D.saves.at("Ds_"));
    require_same_blocks(d,gpu.lri.data_pool.at("Ds_").Ds_ab);
    const std::set<int> all(indices.begin(),indices.end());
    Map out;
    if (exx_real::deliver(gpu,"",std::make_tuple(all,all),out))
        throw std::runtime_error("Complex Gamma density accepted as real");
    gpu.cal_Hs({"","",""});
    out = RI::Communicate_Tensors_Map_Judge::comm_map2_first(gpu.mpi_comm,gpu.Hs,all,all);
    Exchange cpu;
    cpu.set_parallel(MPI_COMM_SELF,atoms,lattice,period);
    cpu.lri.cal_mode = RI::LRI_Cal_Mode::CPU;
    cpu.set_Cs(c,0);
    cpu.set_Vs(v,0);
    cpu.set_Ds(d,0);
    cpu.cal_Hs({"","",""});
    const double error = require_same_blocks(cpu.Hs,out,1e-11);
    if (!(std::abs(cpu.energy-gpu.energy)<=1e-11)) throw std::runtime_error("Gamma energy mismatch");
    RI::GeometryRows::release(gpu);
    if (!rank) std::cout << "Gamma complex ranks=" << ranks << " H_error=" << error << std::endl;
}

// 每个进程至少两个中心，首进程多一个。对照串行 CPU，核查多轮广播及本地 H 的归约。
void check_many_centres(int rank, int ranks)
{
    const int nat = 2*ranks + 1;
    const Exchange::TC period{3,3,1};
    const std::array<Exchange::Tatom_pos,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
    std::map<int, Exchange::Tatom_pos> atoms;
    std::set<int> all;
    Map c,v,d;
    for (int i = 0; i < nat; ++i)
    {
        atoms[i] = {double(i)/nat,0,0};
        all.insert(i);
        const Exchange::TAC key{i,{0,0,0}};
        Tensor t({3,2,2}), w({3,3}), x({2,2});
        t.ptr()[0] = 0.25 + i/128.0;
        t.ptr()[11] = -0.5;
        w.ptr()[0] = 0.75;
        w.ptr()[8] = 0.5;
        x.ptr()[0] = 0.5;
        x.ptr()[3] = 0.25;
        c[i][key] = t;
        v[i][key] = w;
        d[i][key] = x;
    }
    Exchange cpu;
    cpu.set_parallel(MPI_COMM_SELF,atoms,lattice,period);
    cpu.lri.cal_mode = RI::LRI_Cal_Mode::CPU;
    cpu.set_Cs(c,0);
    cpu.set_Vs(v,0);
    cpu.set_Ds(d,0);
    cpu.cal_Hs({"","",""});
    Exchange gpu;
    gpu.set_parallel(MPI_COMM_WORLD,atoms,lattice,period);
    gpu.lri.cal_mode = RI::LRI_Cal_Mode::GPU;
    const auto local = [&](const Map& blocks) {
        Map result;
        for (int i = rank; i < nat; i += ranks) result[i] = blocks.at(i);
        return result;
    };
    using Kind = RI::GeometryRows::Kind;
    if (!RI::GeometryRows::install(gpu,local(c),0,Kind::C) ||
        !RI::GeometryRows::install(gpu,local(v),0,Kind::V))
        throw std::runtime_error("Multi-centre geometry rejected");
    check_views(c,gpu.lri.data_pool.at("Cs_"),true,true);
    check_views(v,gpu.lri.data_pool.at("Vs_"),true,false);
    gpu.lri.data_pool.at("Cs_").split_centres = true;
    gpu.set_Ds(local(d),0);
    require_same_blocks(d,gpu.post_2D.saves.at("Ds_"));
    Map output;
    if (!exx_real::deliver(gpu,"",std::make_tuple(all,all),output) ||
        !(std::abs(cpu.energy-gpu.energy) <= 1e-11))
        throw std::runtime_error("Multi-centre energy mismatch");
    const double error = require_same_blocks(cpu.Hs,output,1e-11);
    auto& cp = gpu.lri.data_pool.at("Cs_");
    auto& vp = gpu.lri.data_pool.at("Vs_");
    if (!cp.resident || !vp.resident) throw std::runtime_error("Missing static EXX blocks");
    std::weak_ptr<RI::GPU_Data::ResidentBlocks<double>> cached_c = cp.resident;
    std::weak_ptr<RI::GPU_Data::ResidentBlocks<double>> cached_v = vp.resident;
    const auto repeat = [&]() {
        output.clear();
        if (!exx_real::deliver(gpu,"",std::make_tuple(all,all),output))
            throw std::runtime_error("Resident EXX fallback");
        require_same_blocks(cpu.Hs,output,1e-11);
    };
    repeat();
    if (cached_c.expired() || cached_v.expired()) throw std::runtime_error("Static EXX cache missed");
    {
        RI::GPU_Backend::Context context(gpu.mpi_comm);
        RI::GPU_Data::prepare_geometry(cp,vp,vp.real_blocks,cp.real_blocks,context.queue(),0);
        if (!cached_c.expired() || !cached_v.expired()) throw std::runtime_error("EXX budget ignored");
    }
    repeat();
    cached_c = cp.resident;
    cached_v = vp.resident;
    if (!RI::GeometryRows::install(gpu,local(c),0,Kind::C) ||
        !RI::GeometryRows::install(gpu,local(v),0,Kind::V) ||
        !cached_c.expired() || !cached_v.expired())
        throw std::runtime_error("Resident geometry survived replacement");
    using Window = RI::MPI_Wrapper::GeometryWindow;
    RI::GeometryRows::release(gpu);
    const int created = Window::creations();
    const int released = Window::releases();
    Map sparse_c = c, sparse_v = v;
    sparse_c.erase(nat - 1);
    sparse_v.erase(nat - 1);
    for (int cycle = 0; cycle < 20; ++cycle)
        for (bool sparse : {false, true, false})
        {
            gpu.set_parallel(MPI_COMM_WORLD,atoms,lattice,period);
            const auto& rows_c = sparse ? sparse_c : c;
            const auto& rows_v = sparse ? sparse_v : v;
            Map own_c, own_v;
            for (const auto& row : rows_c)
                if (row.first % ranks == rank)
                {
                    own_c.emplace(row);
                    own_v.emplace(row.first,rows_v.at(row.first));
                }
            if (!RI::GeometryRows::install(gpu,own_v,0,Kind::V,true) ||
                !RI::GeometryRows::install(gpu,own_c,0,Kind::C,true))
                throw std::runtime_error("Repeated geometry rejected");
            auto& pool = gpu.lri.data_pool;
            pool.at("Cs_").split_centres = true;
            check_views(rows_c,pool.at("Cs_"),true,true);
            check_views(rows_v,pool.at("Vs_"),true,false);
            std::weak_ptr<Window> old_c = pool.at("Cs_").geometry_window;
            std::weak_ptr<Window> old_v = pool.at("Vs_").geometry_window;
            RI::GeometryRows::release(gpu);
            if (!old_c.expired() || !old_v.expired() || !pool.empty() || !gpu.post_2D.saves.empty())
                throw std::runtime_error("Old geometry survived release");
        }
    if (Window::creations()-created != 120 || Window::releases()-released != 120)
        throw std::runtime_error("Unbalanced shared windows");
    if (!rank) std::cout << "geometry_cycles=20 created=120 released=120" << std::endl;
    if (!rank) std::cout << "ranks=" << ranks << " nat=" << nat << " H_error=" << error << std::endl;
}

void check_geometry(Exchange& exx, int rank, const Map& c, bool real)
{
    const auto verify = [&](const Map& local, bool fast) {
        std::weak_ptr<RI::MPI_Wrapper::GeometryWindow> previous = exx.lri.data_pool.at("Cs_").geometry_window;
        exx.set_Cs(local,0.0);
        if (!previous.expired()) throw std::runtime_error("Geometry window leak on replacement");
        const auto& old_pack = exx.lri.data_pool.at("Cs_");
        const Map reference = old_pack.Ds_ab;
        const auto index = old_pack.index_Ds_ab;
        const bool used = RI::GeometryRows::install(exx,local,0.0,RI::GeometryRows::Kind::C);
        if (used != fast) throw std::runtime_error("Wrong C exchange path");
        const auto& pack = exx.lri.data_pool.at("Cs_");
        check_views(reference,pack,fast,true);
        if (pack.index_Ds_ab != index || !exx.flag_finish.Cs)
            throw std::runtime_error("C index changed");
    };
    Map local;
    if (c.count(rank)) local[rank] = c.at(rank);
    if (real)
    {
        Map one_side;
        if (!rank) one_side = local;
        verify(one_side,true);
        // 单个 rank 改用等价自定义筛选器时，整组须退回原广播。
        auto& filter = exx.lri.filter_funcs.at(RI::Label::ab::a);
        const auto saved = filter;
        if (!rank) filter = [saved](const Tensor& t, double threshold) { return saved(t,threshold); };
        bool refused = false;
        try { RI::GeometryRows::install(exx,one_side,0,RI::GeometryRows::Kind::C,true); }
        catch (const std::runtime_error&) { refused = true; }
        if (!refused) throw std::runtime_error("Unexpected private relaxation geometry");
        if (!RI::GeometryRows::install(exx,one_side,0,RI::GeometryRows::Kind::C))
            throw std::runtime_error("Cannot broadcast owner rows");
        check_views(Map{{0,c.at(0)}},exx.lri.data_pool.at("Cs_"),false,true);
        filter = saved;
        verify(one_side,true);
        Map conflict = local;
        if (rank == 1) conflict[0] = c.at(0);
        verify(conflict,false);
        const Exchange::TAC folded{0,{3,0,0}};
        Map images;
        Tensor t({4,2,2});
        t.ptr()[13] = 0.25;
        if (!rank) images[0][folded] = t;
        verify(images,true);
        if (!rank) images[0][{0,{0,0,0}}] = t;
        verify(images,false);
        if (!rank) t.ptr()[13] = Scalar(0,0.5);
        if (!rank) images[0].erase({0,{0,0,0}});
        verify(images,false);
        if (!rank) images[0][folded] = Tensor({4,2});
        if (RI::GeometryRows::install(exx,images,0,RI::GeometryRows::Kind::C))
            throw std::runtime_error("Invalid C dimensions accepted");
        auto& layout = exx.lri.parallel->list_A.at(RI::Label::Aab_Aab::a01b01_a01b01);
        const auto backup = layout.a2;
        if (!rank) layout.a2.clear();
        if (RI::GeometryRows::install(exx,local,0,RI::GeometryRows::Kind::C))
            throw std::runtime_error("Incomplete C receive set accepted");
        layout.a2 = backup;
        const auto columns = layout.b01;
        if (!rank) layout.b01.back() = layout.b01.front();
        if (RI::GeometryRows::install(exx,local,0,RI::GeometryRows::Kind::C))
            throw std::runtime_error("Repeated D receive key accepted");
        layout.b01 = columns;
    }
    verify(local,real);
}

// 对称的 V、D 和不对称的 C。先合并两个中心的贡献再比较 R 与 -R。
void check_crossed(const Map& input, int rank)
{
    using Engine = RI::GPU_Data::SparseExx<int,Exchange::TC,double>;
    using Blocks = Engine::Blocks;
    const Exchange::TC period{3,1,1};
    Blocks c;
    if (!RI::GPU_Data::unpack_real(input,c)) throw std::runtime_error("Expected real C");
    const auto ct = RI::LRI_Cal_Aux::cal_Ds_transpose(c);
    const auto symmetric = [](const std::array<int,2>& size) {
        Blocks data;
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int r = -1; r <= 1; ++r)
                {
                    RI::Tensor<double> t({std::size_t(size[a]),std::size_t(size[b])});
                    for (int i = 0; i < size[a]; ++i)
                        for (int j = 0; j < size[b]; ++j)
                            t(i,j) = std::cos(0.7*(7*(a-b)+i-j+2*r));
                    data[a][{b,{r,0,0}}] = std::move(t);
                }
        return data;
    };
    auto v = symmetric({4,2});
    const auto d = symmetric({2,3});
    if (rank != 0) v.erase(0);
    if (rank != 1) v.erase(1);
    const std::set<int> all{0,1};
    RI::GPU_Backend::Context device(MPI_COMM_WORLD);
    const auto queue = device.queue();
    for (bool perturb : {false,true})
    {
        if (perturb && !rank) v.at(0).at({1,{0,0,0}}).ptr()[0] += 0.05;
        RI::GPU_Data::TensorBuffer<double> data(queue);
        data.append(ct);
        data.append(c);
        data.append(v);
        data.append(d);
        data.upload();
        const auto crossed = [&](bool first) {
            Blocks h;
            Engine{period,queue,data,ct,c,v,d,h,1.0}.crossed(first);
            return RI::Communicate_Tensors_Map_Judge::comm_map2_first(MPI_COMM_WORLD,h,all,all);
        };
        const auto x = crossed(true);
        const auto y = crossed(false);
        double error = 0;
        double scale = 0;
        int missing = 0;
        for (const auto& row : y)
            for (const auto& block : row.second)
            {
                const auto& a = RI::Global_Func::find(x,block.first.first,Exchange::TAC{row.first,{-block.first.second[0],0,0}});
                if (a.empty())
                {
                    ++missing;
                    error = std::max(error,block.second.norm(std::numeric_limits<double>::max()));
                }
            }
        for (const auto& row : x)
            for (const auto& block : row.second)
            {
                const auto& a = block.second;
                const auto& b = RI::Global_Func::find(y,block.first.first,Exchange::TAC{row.first,{-block.first.second[0],0,0}});
                if (b.empty())
                {
                    ++missing;
                    error = std::max(error,a.norm(std::numeric_limits<double>::max()));
                    continue;
                }
                for (std::size_t i = 0; i < a.shape[0]; ++i)
                    for (std::size_t j = 0; j < a.shape[1]; ++j)
                    {
                        error = std::max(error,std::abs(a(i,j)-b(j,i)));
                        scale = std::max(scale,std::abs(a(i,j)));
                    }
            }
        if (!rank) std::cout << "cross perturbed=" << perturb << " max_abs=" << error
                             << " missing=" << missing << " scale=" << scale << std::endl;
    }
}

// 偶周期的半周期像等于自身。即使块全零也不能省略配对键。
void check_pair_gate()
{
    using Blocks = RI::GPU_Data::SparseExx<int,Exchange::TC,double>::Blocks;
    const Exchange::TC period{2,1,1};
    const Exchange::TAC self{0,{-1,0,0}}, other{1,{-1,0,0}};
    const int rank = RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD);
    Blocks c, v, d;
    c[0][self] = RI::Tensor<double>({1,2,2});
    v[0][self] = RI::Tensor<double>({2,2});
    v[0][other] = RI::Tensor<double>({2,3});
    v[1][self] = RI::Tensor<double>({3,2});
    d[0][self] = RI::Tensor<double>({2,2});
    const auto expect = [&](bool ok) {
        if (RI::GPU_Data::symmetric_exx<double>(c,{&v,&d},period,true,MPI_COMM_WORLD) != ok)
            throw std::runtime_error("Incorrect collective EXX symmetry decision");
    };
    expect(true);
    if (!rank) v[1].erase(self);
    expect(false);
    if (!rank) v[1][self] = RI::Tensor<double>({2,3});
    expect(false);
    if (!rank) v[1][self] = RI::Tensor<double>({3,2});
    if (!rank) v[0][other](1,2) = 5e-13;
    expect(true);
    if (!rank) v[0][other](1,2) = 2e-12;
    expect(false);
    v[0][other](1,2) = 0;
    if (!rank) d[0][self](1,0) = std::numeric_limits<double>::infinity();
    expect(false);
    d[0][self](1,0) = 0;
    if (!rank) c[0][self].ptr()[3] = std::numeric_limits<double>::quiet_NaN();
    expect(false);
    Blocks cross, h;
    cross[0][self] = RI::Tensor<double>({2,2});
    cross[0][self](0,1) = 5;
    cross[0][self](1,1) = -3;
    cross[0][other] = RI::Tensor<double>({2,3});
    cross[0][other](1,2) = 4;
    h[0][self] = RI::Tensor<double>({2,2});
    h[0][self](1,0) = 2;
    RI::GPU_Data::add_cross_pair<double>(h,cross,period);
    if (h.at(0).at(self)(0,1) != 5 || h.at(0).at(self)(1,0) != 7 ||
        h.at(0).at(self)(1,1) != -6 || h.at(0).at(other)(1,2) != 4 || h.at(1).at(self)(2,1) != 4)
        throw std::runtime_error("Incorrect periodic cross pair");
}

enum class PairCase { random, symmetric, one_sided };

void check(bool real_geometry, bool real_density, PairCase pair = PairCase::random)
{
    Exchange exx;
    const std::map<int, Exchange::Tatom_pos> atoms{{0,{0,0,0}}, {1,{0.2,0.4,0.3}}};
    const std::array<Exchange::Tatom_pos,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
    const int ranks = RI::MPI_Wrapper::mpi_get_size(MPI_COMM_WORLD);
    const int rank = RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD);
    const Exchange::TC period{3,ranks > 2 ? 3 : 1,1};
    exx.set_parallel(MPI_COMM_SELF, atoms, lattice, period);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<double> sample(-0.3,0.3);
    const std::array<size_t,2> basis{2,3};
    const std::array<size_t,2> aux{4,2};
    const auto generate = [&](char kind, int shift) {
        Map map;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                for (int r = -1; r <= 1; ++r)
                {
                    const int tag = (r + 2*i + j + shift + 3) % 4;
                    if (kind != 'D' && tag == 0) continue;
                    Tensor t;
                    if (kind == 'C') t = Tensor({aux[i],basis[i],basis[j]});
                    if (kind == 'V') t = Tensor({aux[i],aux[j]});
                    if (kind == 'D') t = Tensor({basis[i],basis[j]});
                    const bool real = kind == 'D' ? real_density : real_geometry;
                    for (size_t n = 0; n < t.data->size(); ++n)
                    {
                        const double re = sample(rng);
                        const double im = real ? 0 : sample(rng);
                        t.ptr()[n] = Scalar(re,im) * (tag == 0 ? 0.01 : 1.0);
                    }
                    map[i][{j,{r,0,0}}] = t;
                }
        return map;
    };
    const Map original = generate('C', 0);
    exx.set_Cs(original,0);
    Map v = generate('V',1);
    Map d = generate('D',2);
    const Exchange::TAC perturbed{1,{0,0,0}};
    if (pair != PairCase::random)
    {
        const auto fill = [](Map& blocks, const std::array<size_t,2>& dims, bool density) {
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                    for (int r = -1; r <= 1; ++r)
                    {
                        Tensor t({dims[a],dims[b]});
                        const double scale = density && a != b && !r ? 0.001 : 0.25;
                        for (int i = 0; i < int(dims[a]); ++i)
                            for (int j = 0; j < int(dims[b]); ++j)
                                t(i,j) = scale * std::cos(0.7*(7*(a-b)+i-j+2*r));
                        blocks[a][{b,{r,0,0}}] = std::move(t);
                    }
        };
        fill(v,aux,false);
        fill(d,basis,true);
        if (pair == PairCase::one_sided) v[0][perturbed].ptr()[0] += 0.05;
    }
    exx.set_Vs(v,0);
    exx.set_Ds(d,0.01);
    std::array<Map,3> dc, dv;
    std::array<std::array<Map,3>,3> dcr, dvr;
    for (int a = 0; a < 3; ++a)
    {
        dc[a] = generate('C',a+1);
        dv[a] = generate('V',a);
        for (int b = 0; b < 3; ++b)
        {
            dcr[a][b] = generate('C',a+b);
            dvr[a][b] = generate('V',2*a+b);
        }
    }
    exx.set_dCs(dc,0);
    exx.set_dVs(dv,0);
    exx.set_dCRs(dcr,0);
    exx.set_dVRs(dvr,0);
    using Values = std::vector<Scalar>;
    const auto channel = [&](RI::LRI_Cal_Mode mode, bool joint, const std::string& suffix,
                             bool paired, bool real_input) -> Values
    {
        const std::array<std::string, 5> names{"","",suffix,"",""};
        exx.lri.cal_mode = mode;
        // 仅在 H 收缩时让进程 1 持有未扰动的副本。被扰动行由进程 0 负责。
        const bool gpu_mode = mode == RI::LRI_Cal_Mode::GPU;
        auto& real_v = exx.lri.data_pool.at("Vs_").real_blocks;
        const bool clean_copy = gpu_mode && rank == 1 && pair == PairCase::one_sided;
        RI::Tensor<double> saved;
        if (clean_copy)
        {
            auto& block = real_v.at(0).at(perturbed);
            saved = block;
            block = RI::Tensor<double>(saved.shape);
            std::copy_n(saved.read_ptr(),saved.storage_size(),block.ptr());
            block.ptr()[0] -= 0.05;
        }
        exx.cal_Hs({"","",suffix});
        if (clean_copy) real_v.at(0).at(perturbed) = saved;
        if (gpu_mode && RI::GPU_Data::used_cross_pair() != paired)
            throw std::runtime_error("Unexpected EXX crossed path");
        if (joint)
        {
            RI::GPU_Data::ExxGradient<int, int, 3, Scalar>{exx, names, true}.evaluate(true, true);
            if (RI::GPU_Data::used_gradient_pair() != paired)
                throw std::runtime_error("Unexpected gradient orientation reuse");
        }
        else
        {
            exx.cal_force(names);
            exx.cal_stress(names);
        }
        std::vector<Scalar> values{exx.energy};
        const bool distributed = RI::MPI_Wrapper::mpi_get_size(exx.mpi_comm) > 1;
        const std::set<int> all{0,1};
        Map gathered;
        if (distributed)
        {
            gathered = RI::Communicate_Tensors_Map_Judge::comm_map2_first(exx.mpi_comm, exx.Hs, all, all);
            Map reduced;
            if (RI::RealBlock::distribute(exx.mpi_comm,exx.Hs,reduced,2,exx.period,std::make_tuple(all,all)))
            {
                // CPU 恢复后按周期像分工，三个以上进程可能同时贡献同一元素。
                // LibComm 与 MPI_SUM 的加法顺序可能不同。GPU 的两个中心仍须精确一致。
                const double tolerance = !gpu_mode && ranks > 2 ? 1e-14 : 0;
                require_same_blocks(gathered,reduced,tolerance);
            }
            else if (real_input)
                throw std::runtime_error("Real H did not use block reduction");
        }
        for (const auto& row : (distributed ? gathered : exx.Hs))
            for (const auto& pair : row.second)
                values.insert(values.end(),pair.second.ptr(),pair.second.ptr()+pair.second.data->size());
        const size_t start = values.size();
        for (int a = 0; a < 3; ++a)
        {
            for (int i = 0; i < 2; ++i)
            {
                values.push_back(exx.force[a][i]);
            }
            for (int b = 0; b < 3; ++b)
            {
                values.push_back(exx.stress(a, b));
            }
        }
        if (distributed && joint)
        {
            RI::MPI_Wrapper::mpi_allreduce(values.data()+start, int(values.size()-start), MPI_SUM, exx.mpi_comm);
        }
        return values;
    };
    const auto evaluate = [&](RI::LRI_Cal_Mode mode, bool joint) {
        return channel(mode, joint, "", pair == PairCase::symmetric, real_geometry && real_density);
    };
    const Values cpu = evaluate(RI::LRI_Cal_Mode::CPU, false);

    // 两个后缀必须共用几何，但筛前、筛后密度和结果互不覆盖。
    enum Sample { up, down, empty, complex_down, samples };
    std::array<Map,samples> densities;
    std::array<Values,samples> reference;
    if (pair == PairCase::symmetric)
    {
        densities[up] = d;
        for (const auto& row : d)
            for (const auto& block : row.second)
            {
                const int i = row.first;
                const Exchange::TAC& j = block.first;
                const bool home = i == j.first && j.second[0] == 0;
                densities[down][i][j] = block.second * Scalar(home ? 0.001 : 0.6);
                densities[empty][i][j] = Tensor(block.second.shape);
                densities[complex_down][i][j] = block.second.copy();
            }
        densities[complex_down].at(0).at({1,{1,0,0}}).ptr()[0] += Scalar(0,0.02);
        for (int sample = 0; sample < samples; ++sample)
        {
            exx.set_Ds(densities[sample],0.01,"ref");
            reference[sample] = channel(RI::LRI_Cal_Mode::CPU,false,"ref",false,false);
        }
    }
    const auto owned = [rank](const Map& blocks) {
        Map local;
        if (blocks.count(rank)) local[rank] = blocks.at(rank);
        return local;
    };
    if (ranks > 1)
    {
        // 两个中心，进程数超过中心数时仍须参与集合通信。
        exx.set_parallel(MPI_COMM_WORLD, atoms, lattice, period);
        check_geometry(exx,rank,original,real_geometry);
        const Map local_v = owned(v);
        exx.set_Vs(local_v,0);
        const auto reference_v = exx.lri.data_pool.at("Vs_");
        const bool direct_v = RI::GeometryRows::install(exx,local_v,0,RI::GeometryRows::Kind::V);
        if (direct_v != real_geometry || !exx.flag_finish.Vs ||
            reference_v.index_Ds_ab != exx.lri.data_pool.at("Vs_").index_Ds_ab)
            throw std::runtime_error("Incorrect V communication");
        check_views(reference_v.Ds_ab,exx.lri.data_pool.at("Vs_"),real_geometry,false);
        if (real_geometry && real_density && pair == PairCase::random) check_crossed(original,rank);
        exx.lri.data_pool.at("Cs_").split_centres = true;
        check_density(exx,rank,d,real_density);
        for (auto& entry : exx.lri.data_pool)
        {
            if (entry.first.compare(0, 2, "dC") == 0 || entry.first.compare(0, 2, "dV") == 0)
            {
                entry.second.Ds_ab = owned(entry.second.Ds_ab);
                entry.second.local_derivative = true;
            }
        }
    }
    exx.lri.data_pool.at("Cs_").compact_geometry();
    exx.lri.data_pool.at("Vs_").compact_geometry();
    const std::vector<Scalar> gpu = evaluate(RI::LRI_Cal_Mode::GPU, ranks > 1);
    const auto& transposed = exx.lri.data_pool.at("Cs_").real_transpose;
    const double* cached = transposed.empty() ? nullptr : transposed.begin()->second.begin()->second.read_ptr();
    const std::vector<Scalar> joint = evaluate(RI::LRI_Cal_Mode::GPU, true);
    if (real_geometry && real_density)
    {
        if (!cached || transposed.empty() || transposed.begin()->second.begin()->second.read_ptr() != cached)
        {
            throw std::runtime_error("EXX transpose was not reused");
        }
    }
    if (ranks == 1 && real_geometry && real_density)
    {
        const Map replacement = generate('C', 3);
        exx.set_Cs(replacement, 0);
        if (!transposed.empty() || !exx.lri.data_pool.at("Cs_").real_blocks.empty())
        {
            throw std::runtime_error("EXX geometry cache survived an ion step");
        }
        exx.set_Cs(original, 0);
        exx.lri.data_pool.at("Cs_").compact_geometry();
    }
    // 用二的幂精确拆开应力矩阵，检查 GPU 收缩和切回 CPU 的路径。
    for (auto& entry : exx.lri.data_pool)
    {
        if (entry.first.find("dCRs_") != 0 && entry.first.find("dVRs_") != 0)
        {
            continue;
        }
        for (auto& row : entry.second.Ds_ab)
        {
            for (auto& block : row.second)
            {
                const Scalar scale = row.first == block.first.first ? 0.5 : -2.0;
                block.second = block.second * (Scalar(1) / scale);
                entry.second.stress_weights[row.first][block.first] = scale;
            }
        }
    }
    const auto compact = evaluate(RI::LRI_Cal_Mode::GPU, true);
    RI::Data_Pack<int, std::array<int, 3>, Scalar>::DerivativeCache shared;
    for (auto& entry : exx.lri.data_pool)
    {
        if (entry.first.compare(0, 2, "dC") == 0 || entry.first.compare(0, 2, "dV") == 0)
        {
            entry.second.compact_derivatives(shared);
        }
    }
    const auto packed = evaluate(RI::LRI_Cal_Mode::GPU, true);
    {
        // 仅力路径不能依赖应力包。先移出这两组键，验证后放回同一份数据。
        auto& pool = exx.lri.data_pool;
        auto strain = decltype(exx.lri.data_pool){};
        for (auto it = pool.begin(); it != pool.end(); )
        {
            if (it->first.find("dCRs_") == 0 || it->first.find("dVRs_") == 0)
            {
                strain.emplace(it->first,std::move(it->second));
                it = pool.erase(it);
            }
            else ++it;
        }
        const auto compare_force = [&](int channels) {
            std::array<Scalar,6> values{};
            for (int a = 0; a < 3; ++a)
                for (int i = 0; i < 2; ++i) values[2*a+i] = exx.force[a][i];
            if (ranks > 1) RI::MPI_Wrapper::mpi_allreduce(values.data(),6,MPI_SUM,exx.mpi_comm);
            double error = 0;
            for (int a = 0; a < 3; ++a)
                for (int i = 0; i < 2; ++i)
                {
                    const Scalar expected = cpu.at(cpu.size()-15+5*a+i);
                    const double delta = std::abs(ExxLriDetail::force_factor(channels)*values[2*a+i]
                                                  + (channels == 1 ? 4.0 : 2.0)*expected);
                    if (!(delta <= 1e-11)) throw std::runtime_error("Force-only CPU mismatch");
                    error = std::max(error,delta);
                }
            return error;
        };
        const std::array<std::string,5> names{};
        if (pair == PairCase::symmetric)
        {
            using Kernel = RI::GPU_Data::GradientKernel<int,int,3,Scalar,double>;
            auto& cp = pool.at("Cs_");
            auto& vp = pool.at("Vs_");
            Kernel::Blocks x, y;
            if (!RI::GPU_Data::unpack_real(pool.at("Ds_").Ds_ab,x) ||
                !RI::GPU_Data::unpack_real(exx.post_2D.saves.at("Ds_"),y))
                throw std::runtime_error("Expected real force inputs");
            Kernel{exx,names,true,false,cp.real_blocks,vp.real_blocks,x,y,&cp.real_transpose,false}.run();
            compare_force(1);
        }
        RI::GPU_Data::ExxGradient<int,int,3,Scalar>{exx,names,false}.evaluate(true,false);
        if (RI::GPU_Data::used_gradient_pair() != (pair == PairCase::symmetric))
            throw std::runtime_error("Wrong force-only reuse path");
        const double error = compare_force(1);
        compare_force(2);
        if (!rank) std::cout << "force_only max_error=" << error << std::endl;
        for (auto& entry : strain) pool.emplace(entry.first,std::move(entry.second));
    }
    if (pair == PairCase::symmetric)
    {
        // 只在进程 0 改动筛选掉的密度块。H 输入仍对称，dC 必须全员回退。
        using Kernel = RI::GPU_Data::GradientKernel<int,int,3,Scalar,double>;
        const std::array<std::string,5> names{};
        auto& cp = exx.lri.data_pool.at("Cs_");
        auto& vp = exx.lri.data_pool.at("Vs_");
        const auto& screened = exx.lri.data_pool.at("Ds_").Ds_ab;
        auto& full = exx.post_2D.saves.at("Ds_");
        if (screened.at(0).count(perturbed)) throw std::runtime_error("Expected a screened density block");
        Scalar& entry = full.at(0).at(perturbed).ptr()[0];
        const Scalar saved = entry;
        if (!rank) entry += 0.05;
        Kernel::Blocks x, y;
        if (!RI::GPU_Data::unpack_real(screened,x) || !RI::GPU_Data::unpack_real(full,y))
            throw std::runtime_error("Expected real densities");
        Kernel{exx,names,true,true,cp.real_blocks,vp.real_blocks,x,y,&cp.real_transpose,false}.run();
        const auto force = exx.force;
        const auto stress = exx.stress.copy();
        RI::GPU_Data::ExxGradient<int,int,3,Scalar>{exx,names,true}.evaluate(true,true);
        entry = saved;
        if (RI::GPU_Data::used_gradient_pair()) throw std::runtime_error("Asymmetric full D accepted");
        for (int a = 0; a < 3; ++a)
        {
            for (const auto& f : force[a])
                if (!(std::abs(exx.force[a].at(f.first)-f.second) <= 1e-11))
                    throw std::runtime_error("Fallback force mismatch");
            for (int b = 0; b < 3; ++b)
                if (!(std::abs(exx.stress(a,b)-stress(a,b)) <= 1e-11))
                    throw std::runtime_error("Fallback strain mismatch");
        }
    }
    if (pair == PairCase::symmetric)
    {
        double spin_error = 0;
        double direct_error = 0;
        const auto verify = [&](const Values& actual, Sample sample) {
            const Values& expected = reference[sample];
            if (actual.size() != expected.size()) throw std::runtime_error("Spin block count mismatch");
            for (size_t i = 0; i < actual.size(); ++i)
            {
                const double delta = std::abs(actual[i]-expected[i]);
                if (!(delta <= 1e-11)) throw std::runtime_error("Spin EXX mismatch");
                spin_error = std::max(spin_error,delta);
            }
        };
        const auto install = [&](const std::string& suffix, Sample sample) {
            const Map& input = densities[sample];
            if (ranks == 1) exx.set_Ds(input,0.01,suffix);
            else exx.set_Ds(owned(input),0.01,suffix);
            require_same_blocks(input,exx.post_2D.saves.at("Ds_"+suffix));
        };
        const auto run = [&](const std::string& suffix, Sample sample) {
            const bool real = sample != complex_down;
            const Values result = channel(RI::LRI_Cal_Mode::GPU,true,suffix,real,real);
            verify(result,sample);
            if (ranks > 1)
            {
                const std::set<int> all{0,1};
                const auto gathered = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                    exx.mpi_comm,exx.Hs,all,all);
                const Scalar energy = exx.energy;
                if (real)
                {
                    const auto& full = exx.post_2D.saves.at("Ds_"+suffix);
                    RI::RealBlock::RealMap local;
                    if (!RI::GPU_Data::unpack_real(exx.Hs,local))
                        throw std::runtime_error("Nonreal local H");
                    const auto dots = exx.post_2D.cal_zip_dotc(full,exx.Hs);
                    Scalar expected = 0;
                    for (const auto& row : dots)
                        for (const auto& item : row.second) expected += item.second;
                    Map reduced;
                    if (!RI::RealBlock::distribute(exx.mpi_comm,local,reduced,2,exx.period,std::make_tuple(all,all)))
                        throw std::runtime_error("Direct H reduction rejected");
                    require_same_blocks(gathered,reduced);
                    if (!(std::abs(expected-exx_real::local_energy(full,local)) <= 1e-11))
                        throw std::runtime_error("Local EXX mismatch");
                }
                Map output;
                const bool direct = exx_real::deliver(exx,suffix,std::make_tuple(all,all),output);
                if (direct != real) throw std::runtime_error("Wrong spin delivery path");
                if (direct)
                {
                    // 使用相同 H 的归约须逐元素相等。独立重算时 GPU 原子累加次序可能变化。
                    direct_error = std::max(direct_error,require_same_blocks(gathered,output,1e-11));
                    if (!(std::abs(energy-exx.energy) <= 1e-11))
                        throw std::runtime_error("Reduced EXX mismatch");
                }
            }
            return result;
        };
        install("0",up);
        install("1",up);
        run("0",up);
        run("1",up);
        install("1",down);
        const Values a = run("0",up);
        const Values b = run("1",down);
        if (exx.lri.data_pool.at("Ds_0").Ds_ab.at(0).size() ==
            exx.lri.data_pool.at("Ds_1").Ds_ab.at(0).size())
            throw std::runtime_error("Expected distinct spin supports");
        install("0",down);
        install("1",up);
        const Values c = run("0",down);
        const Values e = run("1",up);
        if (a.size() != b.size()) throw std::runtime_error("Unexpected spin output shape");
        for (size_t i = 0; i < a.size(); ++i)
            if (!(std::abs((a[i]+b[i])-(c[i]+e[i])) <= 1e-11))
                throw std::runtime_error("Spin swap changed total");
        install("0",up);
        install("1",empty);
        run("0",up);
        const Values zero = run("1",empty);
        for (const Scalar& z : zero)
            if (!(std::abs(z) <= 1e-11)) throw std::runtime_error("Nonzero empty-spin contribution");

        // 只有进程 0 的第二个通道缺键或完整 D 超差。另一个通道仍须复用。
        install("1",down);
        auto& screened = exx.lri.data_pool.at("Ds_1").Ds_ab;
        const Exchange::TAC key{1,{1,0,0}};
        const Tensor saved = screened.at(0).at(key);
        if (!rank) screened.at(0).erase(key);
        exx.cal_Hs({"","","1"});
        if (RI::GPU_Data::used_cross_pair()) throw std::runtime_error("Missing spin partner accepted");
        if (!rank) screened.at(0)[key] = saved;
        Scalar& y = exx.post_2D.saves.at("Ds_1").at(0).at(perturbed).ptr()[0];
        const Scalar original_y = y;
        if (!rank) y += 0.05;
        const std::array<std::string,5> names{"","","1","",""};
        RI::GPU_Data::ExxGradient<int,int,3,Scalar>{exx,names,true}.evaluate(true,true);
        if (exx.lri.data_pool.at("Cs_").resident || exx.lri.data_pool.at("Vs_").resident)
            throw std::runtime_error("Gradient retained local H geometry");
        if (RI::GPU_Data::used_gradient_pair()) throw std::runtime_error("Asymmetric spin Y accepted");
        y = original_y;
        run("0",up);

        // 虚部只来自进程 0 的 ↓ 输入。复数回退会展开共享几何。
        install("1",complex_down);
        run("1",complex_down);
        if (exx.lri.data_pool.at("Cs_").resident || exx.lri.data_pool.at("Vs_").resident)
            throw std::runtime_error("Complex channel retained real geometry");
        if (!exx.lri.data_pool.at("Cs_").real_transpose.empty())
            throw std::runtime_error("Stale transpose after complex spin");
        run("0",up);
        install("1",down);
        run("1",down);
        verify(channel(RI::LRI_Cal_Mode::CPU,false,"1",false,true),down);
        verify(channel(RI::LRI_Cal_Mode::CPU,false,"0",false,true),up);
        std::cout << "spin2 rank=" << rank << " max_error=" << spin_error
                  << " direct_H_error=" << direct_error << std::endl;
    }
    const auto restored = evaluate(RI::LRI_Cal_Mode::CPU, false);
    double error = 0;
    for (const auto* result : {&gpu, &joint, &compact, &packed, &restored})
    {
        if (cpu.size() != result->size())
        {
            throw std::runtime_error("EXX block count mismatch");
        }
        for (size_t n = 0; n < cpu.size(); ++n)
        {
            const double diff = std::abs(cpu[n] - (*result)[n]);
            if (!std::isfinite(diff))
            {
                throw std::runtime_error("Nonfinite EXX value");
            }
            error = std::max(error, diff);
        }
    }
    std::cout << "rank=" << rank << " real_geometry=" << real_geometry << " real_density=" << real_density
              << " pair_case=" << int(pair) << " entries=" << cpu.size() << " max_error=" << error << std::endl;
    if (error > 1e-11) throw std::runtime_error("EXX CPU/GPU mismatch");
}

// 单进程仍要执行两类筛选，并保持收发张量的存储相互独立。
void check_local_exchange()
{
    const Exchange::TAC home{0, {0, 0, 0}};
    const Exchange::TAC image{0, {1, 0, 0}};
    const Exchange::TAC other{1, {0, 0, 0}};
    Map input;
    input[0][home] = Tensor({1, 1});
    input[0][home].ptr()[0] = Scalar(0.25, -0.5);
    input[0][image] = input[0][home];
    input[0][other] = input[0][home];
    input[1][home] = input[0][home];
    const std::set<int> atoms{0};
    const std::set<Exchange::TAC> keys{home};
    const Map exact = RI::Communicate_Tensors_Map_Judge::comm_map2(MPI_COMM_WORLD, input, atoms, keys);
    const Map periodic = RI::Communicate_Tensors_Map_Judge::comm_map2_first(MPI_COMM_WORLD, input, atoms, atoms);
    input[0][home].ptr()[0] = 0;
    if (exact.size() != 1 || periodic.size() != 1 || exact.at(0).size() != 1 || periodic.at(0).size() != 2 ||
        exact.at(0).at(home).ptr()[0] != Scalar(0.25, -0.5) || periodic.at(0).at(image).ptr()[0] != Scalar(0.25, -0.5))
    {
        throw std::runtime_error("Incorrect single-rank tensor selection");
    }
}

void check_overlap_cache(int count)
{
    using Cache = hsolver::OverlapCache<Scalar>;
    Cache cache;
    using Point = ModuleBase::Vector3<double>;
    std::vector<Point> k{{0,0,0},{0.1,0,0},{0.2,0,0}};
    k.insert(k.end(), {{0,0,0},{0.1,0,0},{0.2,0,0}});
    std::vector<int> spins{0,0,0,1,1,1};
    std::vector<int> ranks;
    for (int i = 0; i < count; ++i) ranks.push_back(i);
    int desc[9] = {};
    auto expect = [&](Cache::Mode mode) {
        if (cache.prepare(k, spins, 6, 2, 2, desc, ranks) != mode)
            throw std::runtime_error("Unexpected overlap cache decision");
    };
    // 3 个 k 点，2 进程最多各存两个，4/8 进程最多各存一个。
    const auto large = cache.prepare(k, spins, 6, 2, 8192, desc, ranks);
    if (large != (count == 2 ? Cache::disabled : Cache::fill)
        || cache.prepare(k, spins, 6, 2, 8193, desc, ranks) != Cache::disabled)
        throw std::runtime_error("Wrong per-rank S limit");
    expect(Cache::fill);
    std::vector<Scalar> work(4, Scalar(1,2));
    cache.save(0,work);
    cache.save(2,work);
    cache.finish();
    work[0] = 0;
    expect(Cache::reuse);
    if (cache.original(0)[0] != Scalar(1,2)) throw std::runtime_error("S overwritten");
    desc[4] = 2;
    expect(Cache::fill);
    cache.finish();
    std::swap(ranks[0],ranks[1]);
    expect(Cache::fill);
    cache.finish();
    k[1].x = k[4].x = 0.15;
    expect(Cache::fill);
    cache.finish();
    cache.clear();
    expect(Cache::fill);
    k[4].x = 0.16;
    expect(Cache::disabled);
    k[4].x = 0.15;
    spins[4] = 0;
    expect(Cache::disabled);
}

void check_spin_mesh()
{
    using Vector = ModuleBase::Vector3<double>;
    using RI_2D_Comm::detail::time_reversal_density;
    const Vector gamma(0,0,0);
    const Vector k(1.0/3,0,0);
    std::vector<Vector> points{k,gamma,gamma,k};
    std::vector<int> spin{1,0,1,0};
    std::vector<double> weights{2.0/3,1.0/3,1.0/3,2.0/3};
    std::vector<Scalar> a(4,Scalar(1,0));
    std::vector<Scalar> b(4,Scalar(0.5,1e-16));
    std::vector<Scalar> pair(4,Scalar(0.5,-0.25));
    std::vector<const std::vector<Scalar>*> matrices{&pair,&a,&b,&pair};
    const auto expect = [&](int channels, int left, int right) {
        const std::array<int,2> valid = time_reversal_density(channels,3,spin,points,weights,matrices);
        if (valid[0] != left || valid[1] != right)
            throw std::runtime_error("Spin-resolved k-pair check failed");
    };
    expect(2,1,1);
    expect(4,0,0);
    b[1] = Scalar(0.5,1e-9);
    expect(2,1,0);
    b[1] = Scalar(0.5,0);
    points[1] = k;
    expect(2,0,1);
    points[1] = gamma;
    weights[3] = 0.5;
    expect(2,0,1);
    weights[3] = 2.0/3;
    spin[0] = 2;
    expect(2,0,0);
    spin[0] = 1;
    matrices.pop_back();
    expect(2,0,1);
    matrices = {&a,&pair};
    points = {gamma,k};
    weights = {2.0/3,4.0/3};
    spin = {0,0};
    expect(1,1,0);
}

void check_full_invariant_mesh()
{
    using RI_2D_Comm::detail::full_invariant_mesh;
    using Vector = ModuleBase::Vector3<double>;
    std::vector<Scalar> a(4, Scalar(0.2, 4.9e-13));
    std::vector<Scalar> b = a;
    const Vector gamma(0,0,0);
    const auto check_gamma = [&]() {
        return full_invariant_mesh<Scalar>(2, 1, {0,1}, {gamma,gamma}, {1,1}, {&a,&b});
    };
    if (!check_gamma()) throw std::runtime_error("Collinear Gamma mesh rejected");
    b[0] = Scalar(0.25, 1.01e-12);
    if (check_gamma()) throw std::runtime_error("Complex second channel accepted");
    b[0] = Scalar(0.25, std::numeric_limits<double>::quiet_NaN());
    if (check_gamma()) throw std::runtime_error("Nonfinite density accepted");

    std::vector<Vector> points;
    for (int i = 0; i < 8; ++i)
    {
        points.emplace_back(0.5 * (i & 1), -0.5 * ((i >> 1) & 1), 0.5 * (i >> 2));
    }
    const std::vector<int> spin(8, 0);
    std::vector<double> weights(8, 0.25);
    std::vector<const std::vector<Scalar>*> matrices(8, &a);
    const auto check_cube = [&]() { return full_invariant_mesh(1, 8, spin, points, weights, matrices); };
    if (!check_cube()) throw std::runtime_error("Invariant 2x2x2 mesh rejected");
    weights[2] = 0.5;
    if (check_cube()) throw std::runtime_error("Invalid singleton weight accepted");
    weights[2] = 0.25;
    points[7] = Vector(0.5,0.5,0.25);
    if (check_cube()) throw std::runtime_error("Non-invariant point accepted");
    points[7] = Vector(-0.5,0,0);
    if (check_cube()) throw std::runtime_error("Duplicate point accepted");
}

void check_time_reversal()
{
    using RI_2D_Comm::detail::real_at_invariant_k;
    const ModuleBase::Vector3<double> boundary(0.5, -0.5, 0.0);
    const ModuleBase::Vector3<double> interior(0.25, 0.0, 0.0);
    std::vector<Scalar> matrix(4, Scalar(1.0, 1e-16));
    if (!real_at_invariant_k(boundary, matrix) || real_at_invariant_k(interior, matrix))
    {
        throw std::runtime_error("Incorrect invariant k point");
    }
    matrix[1] = Scalar(0.25, 1e-12);
    if (real_at_invariant_k(boundary, matrix))
    {
        throw std::runtime_error("Complex density lost");
    }
}

// 覆盖多个 k 面板、BLAS 步长、尾块和非零初值。
void check_transform(size_t elements, int nk, int rows)
{
    using Vector = ModuleBase::Vector3<double>;
    using Block = RI_2D_Comm::detail::KBlock<Scalar>;
    std::vector<Scalar> input(elements * nk);
    std::vector<Block> blocks;
    std::vector<Vector> positions;
    for (size_t n = 0; n < input.size(); ++n)
        input[n] = Scalar(0.03 * (n % 7), -0.02 * (n % 11));
    for (int k = 0; k < nk; ++k)
        blocks.push_back({input.data() + elements*k, Vector(0.07*k, -0.013*k, 0.11)});
    for (int row = 0; row < rows; ++row)
        positions.emplace_back(row - 0.5, 0.01*row, 0.5);

    const Scalar seed(0.314,0.2);
    std::vector<Scalar> result(elements * rows, seed);
    RI_2D_Comm::detail::transform_cells(blocks, positions, elements, 0.5, result);
    double error = 0;
    for (int row = 0; row < rows; ++row)
    {
        std::vector<Scalar> ref(elements, seed);
        for (const Block& block : blocks)
        {
            const Scalar phase = 0.5 * std::exp(Scalar(0,-ModuleBase::TWO_PI * (block.k * positions[row])));
            for (size_t i = 0; i < elements; ++i)
                ref[i] += block.matrix[i] * phase;
        }
        for (size_t i = 0; i < elements; ++i)
        {
            const double diff = std::abs(ref[i] - result[row*elements+i]);
            if (!std::isfinite(diff)) throw std::runtime_error("Nonfinite Fourier value");
            error = std::max(error, diff);
        }
    }
    std::cout << "elements=" << elements << " nk=" << nk << " rows=" << rows
              << " max_error=" << error << std::endl;
    if (error > 1e-11)
    {
        throw std::runtime_error("Fourier mismatch");
    }
}

// 两个周期像共享同一块数据，检查非连续布局、补零和累加。
void check_tiles(int components)
{
    namespace GPU = RI::GPU_Backend;
    using RI::ExxTiles::Block;
    using RI::ExxTiles::Copy;
    using RI::ExxTiles::transfer;
    GPU::Context context(MPI_COMM_WORLD);
    GPU::Queue queue = context.queue();
    void *stream = ddla::ddlaGetStream(queue);
    const int rows = 257;
    const int cols = 67;
    const int stride = 2 * cols + 3;
    std::vector<double> input(rows * cols * components);
    std::vector<double> panel((rows + 2) * stride * components, 0.0);
    for (size_t n = 0; n < input.size(); ++n)
    {
        input[n] = static_cast<double>(n + 1);
        const int row = n / (cols * components);
        const int offset = n % (cols * components);
        panel[((row + 1) * stride + 1) * components + offset] = input[n];
        panel[((row + 1) * stride + cols + 2) * components + offset] = input[n];
    }
    double *data = nullptr;
    double *packed = nullptr;
    Block *blocks = nullptr;
    GPU::allocate(&data, input.size(), queue);
    GPU::allocate(&packed, panel.size(), queue);
    GPU::allocate(&blocks, 2, queue);
    const Block images[] = {{data, 1, 1, rows, cols}, {data, 1, cols + 2, rows, cols}};
    GPU::upload(2, images, blocks, queue);
    GPU::upload(input.size(), input.data(), data, queue);
    GPU::memset(packed, 0, panel.size() * sizeof(double), queue);
    transfer(stream, Copy::gather, packed, stride, components, blocks, 2);
    GPU::memset(data, 0, input.size() * sizeof(double), queue);
    transfer(stream, Copy::scatter, packed, stride, components, blocks, 1);
    transfer(stream, Copy::add, packed, stride, components, blocks, 2);
    std::vector<double> actual(panel.size());
    std::vector<double> result(input.size());
    GPU::download(actual.size(), packed, actual.data(), queue);
    GPU::download(result.size(), data, result.data(), queue);
    GPU::sync(queue);
    GPU::free(blocks, queue);
    GPU::free(packed, queue);
    GPU::free(data, queue);
    if (actual != panel)
    {
        throw std::runtime_error("Incorrect panel layout");
    }
    for (size_t n = 0; n < input.size(); ++n)
    {
        if (result[n] != 3 * input[n])
        {
            throw std::runtime_error("Incorrect periodic accumulation");
        }
    }
    std::cout << "tile components=" << components << " passed" << std::endl;
}

// 非方阵和非零虚部可区分指标交换、共轭和位移导数的负号。
void check_reverse_integrals()
{
    Tensor c({2,3,4});
    Tensor v({3,4});
    for (size_t i = 0; i < c.data->size(); ++i) c.ptr()[i] = Scalar(i+1, i+2);
    for (size_t i = 0; i < v.data->size(); ++i) v.ptr()[i] = Scalar(i+3, i+4);
    const Tensor cr = LRI_CV_Tools::transpose12(c, /*negate=*/false);
    const auto vr = LRI_CV_Tools::transform_Rm(v);
    const std::array<Tensor,3> dc{c, -c, c};
    const std::array<Tensor,3> dv{v, v, -v};
    const auto dcr = LRI_CV_Tools::transpose12(dc, true);
    const auto dvr = LRI_CV_Tools::transform_Rm(dv);
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 4; ++j)
        {
            if (vr(j,i) != v(i,j)) throw std::runtime_error("V transpose");
            for (size_t a = 0; a < 3; ++a)
                if (dvr[a](j,i) != -dv[a](i,j)) throw std::runtime_error("dV sign");
            for (size_t k = 0; k < 2; ++k)
            {
                if (cr(k,j,i) != c(k,i,j)) throw std::runtime_error("C transpose");
                for (size_t a = 0; a < 3; ++a)
                    if (dcr[a](k,j,i) != -dc[a](k,i,j)) throw std::runtime_error("dC sign");
            }
        }
}

// 独立参考按真实像逐元素累加。负像、偶周期边界、导数相消、先筛后求和均可区分。
void check_periodic_fold()
{
    using Cell = std::array<int,3>;
    using Key = Exchange::TAC;
    using Fold = exx_ions::FoldedBlocks<int, Cell, Scalar>;
    const Cell period{2, 3, 1};
    const int rank = RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD);
    const auto weight = [](int i, const Key& k) {
        const Cell& t = k.second;
        return Scalar(0.25*(k.first-i) + 2*t[0] + 0.5*t[1] - 0.125*t[2]);
    };
    Map input;
    if (rank == 0)
    {
        for (int sign : {-1,1})
        {
            Tensor cancel({2,3});
            cancel.ptr()[3] = Scalar(sign*2, sign);
            input[0][{0,{sign,0,0}}] = cancel;
            Tensor add({3,1,2});
            add.ptr()[1] = Scalar(0.75,0);
            input[0][{1,{sign,-4,sign}}] = add;
        }
        Tensor single({2,2});
        single.ptr()[0] = Scalar(2,1);
        input[0][{2,{-2,1,1}}] = single;
    }
    for (bool stress : {false,true})
    {
        Map expected;
        for (const Map::value_type& row : input)
        {
            for (const Map::mapped_type::value_type& image : row.second)
            {
                Key key = image.first;
                for (int d=0; d<3; ++d)
                {
                    int& x = key.second[d];
                    while (x < -period[d]/2) x += period[d];
                    while (x > (period[d]-1)/2) x -= period[d];
                }
                Tensor& block = expected[row.first][key];
                if (block.empty()) block = Tensor(image.second.shape);
                const Scalar factor = stress ? weight(row.first,image.first) : Scalar(1);
                for (std::size_t n=0; n<block.storage_size(); ++n)
                    block.ptr()[n] += image.second.ptr()[n]*factor;
            }
        }
        if (!rank)
        {
            Map::mapped_type& row = expected.at(0);
            for (Map::mapped_type::iterator it=row.begin(); it!=row.end(); )
            {
                if (it->second.norm(std::numeric_limits<double>::max()) <= 1.0) it=row.erase(it);
                else ++it;
            }
        }
        Fold result = exx_ions::fold_images(input,period,1.0,stress,weight);
        result.stats.report(MPI_COMM_WORLD, stress ? "test_dVR" : "test_V");
        if (!rank)
        {
            if (result.stats.raw!=5 || result.stats.keys!=3 || result.stats.multiple!=2 ||
                result.stats.largest!=2 || result.stats.kept!=expected.at(0).size())
                throw std::runtime_error("Incorrect periodic image counts");
            const Key single{2,{0,1,0}};
            if (result.blocks.at(0).at(single).read_ptr()!=input.at(0).at({2,{-2,1,1}}).read_ptr())
                throw std::runtime_error("Single image was copied");
            if (stress && result.weights.at(0).at({0,{-1,0,0}})!=Scalar(1))
                throw std::runtime_error("Multiple images were weighted twice");
        }
        if (stress)
            for (Map::value_type& row : result.blocks)
                for (Map::mapped_type::value_type& item : row.second)
                    item.second = item.second * result.weights.at(row.first).at(item.first);
        require_same_blocks(expected,result.blocks,1e-11);
    }
    if (!rank && input.at(0).at({0,{-1,0,0}}).ptr()[3]!=Scalar(-2,-1))
        throw std::runtime_error("Integral cache was modified");
}

int main(int argc, char **argv)
{
    int supplied = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &supplied);
    const int ranks = RI::MPI_Wrapper::mpi_get_size(MPI_COMM_WORLD);
    if (ranks != 1 && !RI::RealBlock::supported(ranks)) throw std::runtime_error("Expected 1/2/4/8 ranks");
    if (ranks == 1)
    {
        check_reverse_integrals();
        check_diagonal_columns();
        check_screening();
        check_local_exchange();
        check_time_reversal();
        check_full_invariant_mesh();
        check_spin_mesh();
        for (int count : {2,4,8}) check_overlap_cache(count);
        check_tiles(1);
        check_tiles(2);
        check_transform(17, 131, 11);
        check_transform(262149, 3, 1);
    }
    else
    {
        const int rank = RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD);
        check_hamiltonian(rank,ranks);
        if (ranks >= 4) check_gamma_layout(rank,ranks);
        check_many_centres(rank,ranks);
    }
    check_periodic_fold();
    check_local_density();
    check_orientations();
    check_pair_gate();
    check(true, true, PairCase::symmetric);
    check(true, true, PairCase::one_sided);
    check(true, true);
    check(true, false);
    check(false, false);
    MPI_Finalize();
}
