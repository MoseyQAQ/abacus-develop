//=======================
// AUTHOR : Peize Lin
// DATE :   2022-08-17
//=======================

#ifndef RI_2D_COMM_HPP
#define RI_2D_COMM_HPP
#include "ri_2d_comm.h"
#include "ri_util.h"
#include "source_base/module_external/blas_connector.h"
#include "source_base/tool_title.h"
#include "source_base/timer.h"
#include "source_lcao/lcao_domain.h"
#include "source_io/module_parameter/parameter.h"
#include <Comm/Comm_Assemble/Comm_Assemble.h>
#include <Comm/example/Communicate_Map-1.h>
#include <Comm/example/Communicate_Map-2.h>
#include <RI/comm/example/Communicate_Map_Period.h>
#include <RI/comm/mix/Communicate_Tensors_Map.h>
#include <RI/global/Global_Func-2.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace RI_2D_Comm
{
namespace detail
{
// 完整网格只接受互异的自反点。各自旋通道逐点验证，避免虚部在傅里叶变换中相消。
template <typename T>
bool roundoff_real(const T* values, size_t count)
{
    double scale = 1.0;
    double residual = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        if (!std::isfinite(std::real(values[i])) || !std::isfinite(std::imag(values[i])))
        {
            return false;
        }
        scale = std::max(scale, std::abs(std::real(values[i])));
        residual = std::max(residual, std::abs(std::imag(values[i])));
    }
    return count && residual <= 1e-12 * scale;
}

template <typename T>
bool full_invariant_mesh(int nspin, int full, const std::vector<int>& isk,
                         const std::vector<ModuleBase::Vector3<double>>& kvec,
                         const std::vector<double>& wk, const std::vector<const std::vector<T>*>& matrices)
{
    const size_t count = matrices.size();
    if ((nspin != 1 && nspin != 2) || full < 1 || full > 8 || count != size_t(nspin * full)
        || isk.size() < count || kvec.size() < count || wk.size() < count)
    {
        return false;
    }
    const double tolerance = 16 * std::numeric_limits<double>::epsilon();
    const double weight = (nspin == 1 ? 2.0 : 1.0) / full;
    bool seen[2][8] = {};
    int points[2] = {};
    for (size_t ik = 0; ik < count; ++ik)
    {
        const int spin = isk[ik];
        if (spin < 0 || spin >= nspin || ++points[spin] > full || !(std::abs(wk[ik] - weight) <= tolerance))
        {
            return false;
        }
        int index = 0;
        const auto& k = kvec[ik];
        for (double x : {k.x, k.y, k.z})
        {
            const double twice = 2 * std::remainder(x, 1.0);
            if (!(std::abs(twice - std::round(twice)) <= tolerance))
            {
                return false;
            }
            index = 2 * index + int(std::abs(twice) > 0.5);
        }
        if (seen[spin][index] || !matrices[ik] || !roundoff_real(matrices[ik]->data(), matrices[ik]->size()))
        {
            return false;
        }
        seen[spin][index] = true;
    }
    return true;
}

// A time-reversal reduced mesh has pairs {k,-k} and singletons with 2k=G.
// Check the singleton matrices before using D(R) = D(R)*. Even on this mesh
// a state that breaks time reversal must retain the complex contraction.
template <typename T>
bool real_at_invariant_k(const ModuleBase::Vector3<double> &k, const std::vector<T> &matrix)
{
    const double eps = std::numeric_limits<double>::epsilon();
    for (const double x : {k.x, k.y, k.z})
    {
        if (!(std::abs(2 * x - std::round(2 * x)) <= 16 * eps))
        {
            return false;
        }
    }
    double scale = 0;
    double residual = 0;
    for (const T &value : matrix)
    {
        if (!std::isfinite(std::real(value)) || !std::isfinite(std::imag(value)))
        {
            return false;
        }
        scale = std::max(scale, std::abs(std::real(value)));
        residual = std::max(residual, std::abs(std::imag(value)));
    }
    // Roundoff in a sum over at most sqrt(matrix.size()) occupied orbitals.
    return residual <= 4 * eps * std::sqrt(matrix.size()) * scale;
}

// Collinear spins have independent k,-k pairs. The weight sum is two
// for a spin-degenerate list and one for each explicit spin channel.
template <typename T>
std::array<int, 2> time_reversal_density(const int nspin,
                                         const int full,
                                         const std::vector<int>& isk,
                                         const std::vector<ModuleBase::Vector3<double>>& kvec,
                                         const std::vector<double>& wk,
                                         const std::vector<const std::vector<T>*>& matrices)
{
    const size_t count = matrices.size();
    if ((nspin != 1 && nspin != 2) || full <= 0 || count == 0 || isk.size() < count ||
        kvec.size() < count || wk.size() < count)
    {
        return {0, 0};
    }
    std::array<int, 2> valid = {1, nspin == 2};
    std::array<int, 2> covered = {0, 0};
    std::array<int, 2> points = {0, 0};
    const double degeneracy = nspin == 1 ? 2.0 : 1.0;
    const double tolerance = 16 * std::numeric_limits<double>::epsilon() * full;
    for (size_t ik = 0; ik < count; ++ik)
    {
        const int spin = isk[ik];
        if (spin < 0 || spin >= nspin)
        {
            return {0, 0};
        }
        ++points[spin];
        const double weight = wk[ik] * full / degeneracy;
        const ModuleBase::Vector3<double>& k = kvec[ik];
        if (!matrices[ik] || matrices[ik]->empty() || !std::isfinite(k.x) ||
            !std::isfinite(k.y) || !std::isfinite(k.z))
        {
            valid[spin] = 0;
        }
        else if (std::abs(weight - 2) <= tolerance)
        {
            if (nspin == 2)
            {
                for (const T& value : *matrices[ik])
                {
                    if (!std::isfinite(std::real(value)) || !std::isfinite(std::imag(value)))
                    {
                        valid[spin] = 0;
                        break;
                    }
                }
            }
            covered[spin] += 2;
        }
        else if (std::abs(weight - 1) <= tolerance && real_at_invariant_k(k, *matrices[ik]))
        {
            ++covered[spin];
        }
        else
        {
            valid[spin] = 0;
        }
    }
    for (int spin = 0; spin < nspin; ++spin)
    {
        valid[spin] &= points[spin] < full && covered[spin] == full;
    }
    return valid;
}

// 在一组 R 上同时计算 sum_k exp(-ikR) D(k)，不为每个 (k,R) 复制密度矩阵。
// 时间反演配对项取实部，未配对项保留完整复数。两组独立累加。
template <typename T>
struct KBlock
{
    const T* matrix;
    ModuleBase::Vector3<double> k;
};

template <typename T>
void transform_cells(const std::vector<KBlock<T>>& blocks,
                     const std::vector<ModuleBase::Vector3<double>>& positions,
                     const size_t elements,
                     const double spin_factor,
                     std::vector<T>& result)
{
    if (blocks.empty() || elements == 0)
    {
        return;
    }
    const int rows = positions.size();
    // 限制每个线程的打包空间，即使轨道数或 k 点数增加也无需复制全部输入。
    const size_t tile = std::min<size_t>(elements, 262144);
    const size_t panel = std::min<size_t>(64, 262144 / tile);
    std::vector<T> phase(rows * panel);
    std::vector<T> packed(panel * tile);
    for (size_t first = 0; first < blocks.size(); first += panel)
    {
        const int count = std::min(panel, blocks.size() - first);
        for (int ik = 0; ik < count; ++ik)
        {
            const KBlock<T>& block = blocks[first + ik];
            for (int ir = 0; ir < rows; ++ir)
            {
                const double angle = -ModuleBase::TWO_PI * (block.k * positions[ir]);
                const std::complex<double> value = std::exp(ModuleBase::IMAG_UNIT * angle);
                phase[ir * count + ik] = RI::Global_Func::convert<T>(value) * spin_factor;
            }
        }
        for (size_t offset = 0; offset < elements; offset += tile)
        {
            const int width = std::min(tile, elements - offset);
            for (int ik = 0; ik < count; ++ik)
            {
                std::copy_n(blocks[first + ik].matrix + offset, width, packed.data() + ik * width);
            }
            // 大矩阵每次只处理一个 R，避免 BLAS 整数步长溢出。
            const int stride = rows == 1 ? width : static_cast<int>(elements);
            const T one(1);
            BlasConnector::gemm('N', 'N', rows, width, count, one, phase.data(), count,
                                packed.data(), width, one, result.data() + offset, stride);
        }
    }
}

struct Orbital
{
    int atom;
    int orbital;
    int spin;
    size_t size;
};

inline std::vector<Orbital> local_orbitals(const UnitCell& ucell,
                                           const Parallel_Blkcyclic& pv,
                                           const int count,
                                           const bool columns)
{
    std::vector<Orbital> result(count);
    for (int i = 0; i < count; ++i)
    {
        const int global = columns ? pv.icglb(i) : pv.irglb(i);
        Orbital& item = result[i];
        std::tie(item.atom, item.orbital, item.spin) = get_iat_iw_is_block(ucell, global);
        item.size = ucell.atoms[ucell.iat2it[item.atom]].nw;
    }
    return result;
}
} // namespace detail
} // namespace RI_2D_Comm

template<typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR(const UnitCell& ucell,
                                const K_Vectors & kv,
                                const std::vector<const Tmatrix*>&mks_2D,
                                const Parallel_Blkcyclic & pv,
                                const int nspin,
                                const bool spgsym)
-> std::vector<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>>
{
    ModuleBase::TITLE("RI_2D_Comm","split_m2D_ktoR");
    ModuleBase::timer::start("RI_2D_Comm", "split_m2D_ktoR");
    const TC period = RI_Util::get_Born_vonKarmen_period(kv);
    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D
        = (period == TC{1, 1, 1})
              ? RI_2D_Comm::split_m2D_ktoR_gamma<Tdata, Tmatrix>(ucell, mks_2D, pv, nspin)
              : RI_2D_Comm::split_m2D_ktoR_k<Tdata, Tmatrix>(ucell, kv, mks_2D, pv, nspin, spgsym);
    ModuleBase::timer::end("RI_2D_Comm", "split_m2D_ktoR");
    return mRs_a2D;
}

template<typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR_gamma(const UnitCell& ucell,
                                        const std::vector<const Tmatrix*>& mks_2D,
                                        const Parallel_Blkcyclic& pv,
                                        const int nspin)
-> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
    ModuleBase::TITLE("RI_2D_Comm","split_m2D_ktoR_gamma");
    ModuleBase::timer::start("RI_2D_Comm", "split_m2D_ktoR_gamma");

    const std::map<int,int> nspin_k = {{1,1}, {2,2}, {4,1}};
    const double SPIN_multiple = std::map<int, double>{ {1,0.5}, {2,1}, {4,1} }.at(nspin);							// why?
    const TC cell = {0, 0, 0};

    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D(nspin);

    #ifdef _OPENMP
        // pre-init all outer maps mRs_a2D[is_b][iat] to avoid concurrent std::map rebalancing
        for (int is_b = 0; is_b < nspin; ++is_b)
            for (int iat0 = 0; iat0 < ucell.nat; ++iat0)
                mRs_a2D[is_b][iat0];

        std::vector<omp_lock_t> locks(ucell.nat);
        for (omp_lock_t& l : locks)
            omp_init_lock(&l);
    #endif

    for (int is_k = 0; is_k < nspin_k.at(nspin); ++is_k)
    {
        using Tdata_m = typename Tmatrix::value_type;
        RI::Tensor<Tdata_m> mk_2D
            = RI_Util::Vector_to_Tensor<Tdata_m>(*mks_2D[is_k], pv.ncloc(), pv.nrloc());
        const Tdata_m frac = RI::Global_Func::convert<Tdata_m>(SPIN_multiple);
        RI::Tensor<Tdata> mR_2D = RI::Global_Func::convert<Tdata>(mk_2D * frac);

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int iwt0_2D = 0; iwt0_2D != mR_2D.shape[0]; ++iwt0_2D)
        {
            const int iwt0 = ModuleBase::GlobalFunc::IS_COLUMN_MAJOR_KS_SOLVER(PARAM.inp.ks_solver)
                ? pv.icglb(iwt0_2D)
                : pv.irglb(iwt0_2D);
            int iat0, iw0_b, is0_b;
            std::tie(iat0, iw0_b, is0_b) = RI_2D_Comm::get_iat_iw_is_block(ucell, iwt0);
            const int it0 = ucell.iat2it[iat0];
            for (int iwt1_2D = 0; iwt1_2D != mR_2D.shape[1]; ++iwt1_2D)
            {
                const int iwt1 = ModuleBase::GlobalFunc::IS_COLUMN_MAJOR_KS_SOLVER(PARAM.inp.ks_solver)
                    ? pv.irglb(iwt1_2D)
                    : pv.icglb(iwt1_2D);
                int iat1, iw1_b, is1_b;
                std::tie(iat1, iw1_b, is1_b) = RI_2D_Comm::get_iat_iw_is_block(ucell, iwt1);
                const int it1 = ucell.iat2it[iat1];

                const int is_b = RI_2D_Comm::get_is_block(is_k, is0_b, is1_b);
              #ifdef _OPENMP
                omp_set_lock(&locks[iat0]);
              #endif
                RI::Tensor<Tdata>& mR_a2D = mRs_a2D[is_b][iat0][{iat1, cell}];
                if (mR_a2D.empty())
                {
                    mR_a2D = RI::Tensor<Tdata>(
                        {static_cast<size_t>(ucell.atoms[it0].nw),
                         static_cast<size_t>(ucell.atoms[it1].nw)});
                }
                mR_a2D(iw0_b, iw1_b) = mR_2D(iwt0_2D, iwt1_2D);
              #ifdef _OPENMP
                omp_unset_lock(&locks[iat0]);
              #endif
            }
        }
    }

    #ifdef _OPENMP
        for (omp_lock_t& l : locks)
            omp_destroy_lock(&l);

        // prune empty inner maps created by pre-init
        for (int is_b = 0; is_b < nspin; ++is_b)
            for (auto it = mRs_a2D[is_b].begin(); it != mRs_a2D[is_b].end();)
            {
                if (it->second.empty())
                    it = mRs_a2D[is_b].erase(it);
                else
                    ++it;
            }
    #endif

    ModuleBase::timer::end("RI_2D_Comm", "split_m2D_ktoR_gamma");
    return mRs_a2D;
}

template<typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR_k(const UnitCell& ucell,
                                        const K_Vectors& kv,
                                        const std::vector<const Tmatrix*>& mks_2D,
                                        const Parallel_Blkcyclic& pv,
                                        const int nspin,
                                        const bool spgsym)
-> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
    ModuleBase::TITLE("RI_2D_Comm","split_m2D_ktoR_k");
    ModuleBase::timer::start("RI_2D_Comm", "split_m2D_ktoR_k");

    const TC period = RI_Util::get_Born_vonKarmen_period(kv);
    const std::map<int,int> nspin_k = {{1,1}, {2,2}, {4,1}};
    const double SPIN_multiple = std::map<int, double>{ {1,0.5}, {2,1}, {4,1} }.at(nspin);							// why?

    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D(nspin);
    const bool column_major = ModuleBase::GlobalFunc::IS_COLUMN_MAJOR_KS_SOLVER(PARAM.inp.ks_solver);
    const std::vector<detail::Orbital> outer = detail::local_orbitals(ucell, pv, pv.ncloc(), column_major);
    const std::vector<detail::Orbital> inner = detail::local_orbitals(ucell, pv, pv.nrloc(), !column_major);
    const std::vector<TC> cells = RI_Util::get_Born_von_Karmen_cells(period);
    const size_t elements = outer.size() * inner.size();
    const size_t batch = std::min<size_t>(32, std::max<size_t>(1, 524288 / std::max<size_t>(elements, 1)));
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D_thread(nspin);
        for (int is_k = 0; is_k < nspin_k.at(nspin); ++is_k)
        {
            const std::vector<int> ik_list = RI_2D_Comm::get_ik_list(kv, is_k);
            using Scalar = typename Tmatrix::value_type;
            using Block = RI_2D_Comm::detail::KBlock<Scalar>;
            std::vector<Block> paired;
            std::vector<Block> full;
            int ik_full = is_k * kv.get_nkstot_nospin();
            for (const int ik : ik_list)
            {
                if (spgsym)
                {
                    for (const std::pair<const int, ModuleBase::Vector3<double>>& member : kv.kstars[ik % ik_list.size()])
                    {
                        const ModuleBase::Vector3<double> k = member.second * ucell.G;
                        full.push_back({mks_2D[ik_full]->data(), k});
                        ++ik_full;
                    }
                    continue;
                }
                const Block block{mks_2D[ik]->data(), kv.kvec_c[ik]};
                const long multiplicity = std::lround(SPIN_multiple * kv.wk[ik] * kv.get_nkstot_nospin());
                if (multiplicity == 2)
                {
                    paired.push_back(block);
                }
                else
                {
                    full.push_back(block);
                }
            }
            #pragma omp for schedule(dynamic)
            for (size_t begin = 0; begin < cells.size(); begin += batch)
            {
                const size_t rows = std::min(batch, cells.size() - begin);
                std::vector<ModuleBase::Vector3<double>> positions(rows);
                for (size_t ir = 0; ir < rows; ++ir)
                {
                    positions[ir] = RI_Util::array3_to_Vector3(cells[begin + ir]) * ucell.latvec;
                }
                std::vector<Scalar> values(rows * elements);
                RI_2D_Comm::detail::transform_cells(paired, positions, elements, SPIN_multiple, values);
                if (!paired.empty())
                {
                    for (Scalar& value : values)
                    {
                        value = std::real(value);
                    }
                }
                RI_2D_Comm::detail::transform_cells(full, positions, elements, SPIN_multiple, values);
                for (size_t ir = 0; ir < rows; ++ir)
                {
                    const TC& cell = cells[begin + ir];
                    size_t index = ir * elements;
                    for (const detail::Orbital& a : outer)
                    {
                        for (const detail::Orbital& b : inner)
                        {
                            const int spin = get_is_block(is_k, a.spin, b.spin);
                            RI::Tensor<Tdata>& matrix = mRs_a2D_thread[spin][a.atom][{b.atom, cell}];
                            if (matrix.empty())
                            {
                                matrix = RI::Tensor<Tdata>({a.size, b.size});
                            }
                            matrix(a.orbital, b.orbital) = RI::Global_Func::convert<Tdata>(values[index]);
                            ++index;
                        }
                    }
                }
            } // end for icell
        } // end for is_k

        #ifdef _OPENMP
        #pragma omp critical
        #endif
        {
            for(int is=0; is<nspin; ++is)
                for(auto &mRs_A : mRs_a2D_thread[is])
                    for(auto &mRs_B : mRs_A.second)
                    {
                        assert(mRs_a2D[is][mRs_A.first][mRs_B.first].empty());
                        mRs_a2D[is][mRs_A.first][mRs_B.first] = std::move(mRs_B.second);
                    }
        }
    } // end #pragma omp parallel
    ModuleBase::timer::end("RI_2D_Comm", "split_m2D_ktoR_k");
    return mRs_a2D;
}


template<typename Tdata, typename TK>
void RI_2D_Comm::add_Hexx(
    const UnitCell &ucell,
    const K_Vectors &kv,
    const int ik,
    const double alpha,
    const std::vector<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>> &Hs,
    const Parallel_Orbitals& pv,
    TK* hk)
{
    ModuleBase::TITLE("RI_2D_Comm","add_Hexx");
    ModuleBase::timer::start("RI_2D_Comm", "add_Hexx");

    const std::map<int, std::vector<int>> is_list = {{1,{0}}, {2,{kv.isk[ik]}}, {4,{0,1,2,3}}};
    for(const int is_b : is_list.at(PARAM.inp.nspin))
    {
        int is0_b, is1_b;
        std::tie(is0_b,is1_b) = RI_2D_Comm::split_is_block(is_b);
        for(const auto &Hs_tmpA : Hs[is_b])
        {
            const TA &iat0 = Hs_tmpA.first;
            for(const auto &Hs_tmpB : Hs_tmpA.second)
            {
                const TA &iat1 = Hs_tmpB.first.first;
                const TC &cell1 = Hs_tmpB.first.second;
                const std::complex<double> frac = alpha
                    * std::exp( ModuleBase::TWO_PI*ModuleBase::IMAG_UNIT * (kv.kvec_c[ik] * (RI_Util::array3_to_Vector3(cell1)*ucell.latvec)) );
                const RI::Tensor<Tdata> &H = Hs_tmpB.second;
                for(size_t iw0_b=0; iw0_b<H.shape[0]; ++iw0_b)
                {
                    const int iwt0 = RI_2D_Comm::get_iwt(ucell,iat0, iw0_b, is0_b);
                    if (pv.para_2d().irloc(iwt0) < 0) {
                        continue;
                    }
                    for(size_t iw1_b=0; iw1_b<H.shape[1]; ++iw1_b)
                    {
                        const int iwt1 = RI_2D_Comm::get_iwt(ucell,iat1, iw1_b, is1_b);
                        if (pv.para_2d().icloc(iwt1) < 0) {
                            continue;
                        }
                        LCAO_domain::set_mat2d(iwt0, iwt1, RI::Global_Func::convert<TK>(H(iw0_b, iw1_b)) * RI::Global_Func::convert<TK>(frac), pv, hk);
                    }
                }
            }
        }
    }
    ModuleBase::timer::end("RI_2D_Comm", "add_Hexx");
}


template<typename Tdata, typename TR>
void RI_2D_Comm::add_HexxR(
    const int current_spin,
    const double alpha,
    const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& Hs,
    const Parallel_Orbitals& pv,
    const int npol,
    hamilt::HContainer<TR>& hR,
    const RI::Cell_Nearest<int, int, 3, double, 3>* const cell_nearest)
{
    ModuleBase::TITLE("RI_2D_Comm", "add_HexxR");
    ModuleBase::timer::start("RI_2D_Comm", "add_HexxR");
    const std::map<int, std::vector<int>> is_list = { {1,{0}}, {2,{current_spin}}, {4,{0,1,2,3}} };
    for (const int is_hs : is_list.at(PARAM.inp.nspin))
    {
        int is0_b = 0, is1_b = 0;
        std::tie(is0_b, is1_b) = RI_2D_Comm::split_is_block(is_hs);
        for (const auto& Hs_tmpA : Hs[is_hs])
        {
            const TA& iat0 = Hs_tmpA.first;
            for (const auto& Hs_tmpB : Hs_tmpA.second)
            {
                const TA& iat1 = Hs_tmpB.first.first;
                const TC& cell = Hs_tmpB.first.second;
                const Abfs::Vector3_Order<int> R = RI_Util::array3_to_Vector3(
                    (cell_nearest ?
                        cell_nearest->get_cell_nearest_discrete(iat0, iat1, cell)
                        : cell));
                hamilt::BaseMatrix<TR>* HlocR = hR.find_matrix(iat0, iat1, R.x, R.y, R.z);
                std::vector<int> row_indexes = pv.get_indexes_row(iat0);
                std::vector<int> col_indexes = pv.get_indexes_col(iat1);
                const RI::Tensor<Tdata>& HexxR = (Tdata)alpha * Hs_tmpB.second;
                for (int lw0_b = 0;lw0_b < row_indexes.size();lw0_b += npol)    // block
                {
                    const int& gw0 = row_indexes[lw0_b] / npol;
                    const int& lw0 = (npol == 2) ? (lw0_b + is0_b) : lw0_b;
                    for (int lw1_b = 0;lw1_b < col_indexes.size();lw1_b += npol)
                    {
                        const int& gw1 = col_indexes[lw1_b] / npol;
                        const int& lw1 = (npol == 2) ? (lw1_b + is1_b) : lw1_b;
                        HlocR->add_element(lw0, lw1, RI::Global_Func::convert<TR>(HexxR(gw0, gw1)));
                    }
                }
            }
        }
    }

    ModuleBase::timer::end("RI_2D_Comm", "add_HexxR");
}

// DM(R) format conversion: HContainer<TR> -> Ds (atom-pair / cell map).
// This is the real-space (DM(R)) counterpart of split_m2D_ktoR (which converts DM(k)),
// and the inverse of add_HexxR (which converts Ds -> HContainer); it therefore reuses the
// exact same atom/orbital/spin-block index mapping as add_HexxR.
// dm_container is the DM(R) vector returned by DensityMatrix::get_dmr_vec():
//   nspin==1 : size 1 (container 0  -> spin-block 0)
//   nspin==2 : size 2 (container is -> spin-block is)
//   nspin==4 : size 1 (container 0 holds the 2x2 npol blocks -> spin-blocks 0,1,2,3)
template <typename TR, typename Tdata>
auto RI_2D_Comm::dm_container_to_Ds(
    const std::vector<hamilt::HContainer<TR>*>& dm_container,
    const UnitCell& ucell,
    const Parallel_Orbitals& pv,
    const int nspin)
-> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
    ModuleBase::TITLE("RI_2D_Comm", "dm_container_to_Ds");
    ModuleBase::timer::start("RI_2D_Comm", "dm_container_to_Ds");

    const int npol = (nspin == 4) ? 2 : 1;
    // same spin prefactor as split_m2D_ktoR: DM(R) carries the full (spin-summed) occupation,
    // while Ds is the single-spin-channel density matrix
    const double SPIN_multiple = std::map<int, double>{ {1, 0.5}, {2, 1}, {4, 1} }.at(nspin);

    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> Ds(nspin);

    for (int ic = 0; ic < static_cast<int>(dm_container.size()); ++ic)
    {
        const hamilt::HContainer<TR>& dmR = *dm_container[ic];
        // spin-blocks carried by this container (cf. add_HexxR's is_list)
        const std::vector<int> is_list = (nspin == 4)
            ? std::vector<int>{ 0, 1, 2, 3 }
            : std::vector<int>{ ic };
        for (int iap = 0; iap < static_cast<int>(dmR.size_atom_pairs()); ++iap)
        {
            const hamilt::AtomPair<TR>& ap = dmR.get_atom_pair(iap);
            const int iat0 = ap.get_atom_i();
            const int iat1 = ap.get_atom_j();
            const int it0 = ucell.iat2it[iat0];
            const int it1 = ucell.iat2it[iat1];
            const std::vector<int> row_indexes = pv.get_indexes_row(iat0);
            const std::vector<int> col_indexes = pv.get_indexes_col(iat1);
            for (int iR = 0; iR < ap.get_R_size(); ++iR)
            {
                const ModuleBase::Vector3<int> R_index = ap.get_R_index(iR);
                const TC cell = { R_index.x, R_index.y, R_index.z };
                const hamilt::BaseMatrix<TR>* const dm_mat = ap.find_matrix(R_index);
                if (dm_mat == nullptr) { continue; }
                for (const int is_b : is_list)
                {
                    int is0_b = 0, is1_b = 0;
                    std::tie(is0_b, is1_b) = RI_2D_Comm::split_is_block(is_b);
                    RI::Tensor<Tdata>& D = Ds[is_b][iat0][{iat1, cell}];
                    if (D.empty())
                    {
                        D = RI::Tensor<Tdata>(
                            { static_cast<size_t>(ucell.atoms[it0].nw),
                              static_cast<size_t>(ucell.atoms[it1].nw) });
                    }
                    for (int lw0_b = 0; lw0_b < static_cast<int>(row_indexes.size()); lw0_b += npol)
                    {
                        const int gw0 = row_indexes[lw0_b] / npol;
                        const int lw0 = (npol == 2) ? (lw0_b + is0_b) : lw0_b;
                        for (int lw1_b = 0; lw1_b < static_cast<int>(col_indexes.size()); lw1_b += npol)
                        {
                            const int gw1 = col_indexes[lw1_b] / npol;
                            const int lw1 = (npol == 2) ? (lw1_b + is1_b) : lw1_b;
                            D(gw0, gw1) = RI::Global_Func::convert<Tdata>(
                                SPIN_multiple * dm_mat->get_value(lw0, lw1));
                        }
                    }
                }
            }
        }
    }

    ModuleBase::timer::end("RI_2D_Comm", "dm_container_to_Ds");
    return Ds;
}

template <typename TA, typename TAC, typename T>
std::map<TA, std::map<TAC, T>> RI_2D_Comm::comm_map2_first(const MPI_Comm& mpi_comm,
                                                           const std::map<TA, std::map<TAC, T>>& Ds_in,
                                                           const std::set<TA>& s0,
                                                           const std::set<TA>& s1)
{
    RI::Communicate_Map_Period::Judge_Map2_First<TA> judge;
    judge.s0 = s0;
    judge.s1 = s1;
    return comm_map2(mpi_comm, Ds_in, judge);
}

template <typename TA, typename TAC, typename T, typename Tjudge>
std::map<TA, std::map<TAC, T>> RI_2D_Comm::comm_map2(const MPI_Comm& mpi_comm,
                                                     const std::map<TA, std::map<TAC, T>>& Ds_in,
                                                     const Tjudge& judge)
{
    Comm::Comm_Assemble<std::tuple<TA, TAC>, T, std::map<TA, std::map<TAC, T>>, Tjudge, std::map<TA, std::map<TAC, T>>>
        com(mpi_comm);

    com.traverse_keys_provide = Comm::Communicate_Map::traverse_keys<TA, TAC, T>;
    com.get_value_provide = Comm::Communicate_Map::get_value<TA, TAC, T>;
    com.set_value_require = set_value_add<TA, TAC, T>;
    com.flag_lock_set_value = Comm::Comm_Tools::Lock_Type::Copy_merge;
    com.init_datas_local = Comm::Communicate_Map::init_datas_local<TA, TAC, T>;
    com.add_datas = add_datas<TA, TAC, T>;

    std::map<TA, std::map<TAC, T>> Ds_out;
    com.communicate(Ds_in, judge, Ds_out);
    return Ds_out;
}

template <typename Tkey, typename Tvalue>
void RI_2D_Comm::set_value_add(Tkey&& key, Tvalue&& value, std::map<Tkey, Tvalue>& data)
{
    using namespace RI::Array_Operator;
    auto ptr = data.find(key);
    if (ptr == data.end())
        data[key] = std::move(value);
    else
        ptr->second = ptr->second + std::move(value);
}

template <typename Tkey0, typename Tkey1, typename Tvalue>
void RI_2D_Comm::set_value_add(std::tuple<Tkey0, Tkey1>&& key,
                               Tvalue&& value,
                               std::map<Tkey0, std::map<Tkey1, Tvalue>>& data)
{
    set_value_add(std::move(std::get<1>(key)), std::move(value), data[std::get<0>(key)]);
}

template <typename Tkey, typename Tvalue>
void RI_2D_Comm::add_datas(std::map<Tkey, Tvalue>&& data_local, std::map<Tkey, Tvalue>& data_recv)
{
    using namespace RI::Array_Operator;
    auto ptr_local = data_local.begin();
    auto ptr_recv = data_recv.begin();
    for (; ptr_local != data_local.end() && ptr_recv != data_recv.end();)
    {
        const Tkey& key_local = ptr_local->first;
        const Tkey& key_recv = ptr_recv->first;
        if (key_local == key_recv)
        {
            ptr_recv->second = ptr_recv->second + std::move(ptr_local->second);
            ++ptr_local;
            ++ptr_recv;
        }
        else if (key_local < key_recv)
        {
            ptr_recv = data_recv.emplace_hint(ptr_recv, key_local, std::move(ptr_local->second));
            ++ptr_local;
        }
        else
        {
            ++ptr_recv;
        }
    }
    for (; ptr_local != data_local.end(); ++ptr_local)
    {
        ptr_recv = data_recv.emplace_hint(ptr_recv, ptr_local->first, std::move(ptr_local->second));
    }
}

template <typename Tkey0, typename Tkey1, typename Tvalue>
void RI_2D_Comm::add_datas(std::map<Tkey0, std::map<Tkey1, Tvalue>>&& data_local,
                           std::map<Tkey0, std::map<Tkey1, Tvalue>>& data_recv)
{
    auto ptr_local = data_local.begin();
    auto ptr_recv = data_recv.begin();
    for (; ptr_local != data_local.end() && ptr_recv != data_recv.end();)
    {
        const Tkey0& key_local = ptr_local->first;
        const Tkey0& key_recv = ptr_recv->first;
        if (key_local == key_recv)
        {
            add_datas(std::move(ptr_local->second), ptr_recv->second);
            ++ptr_local;
            ++ptr_recv;
        }
        else if (key_local < key_recv)
        {
            ptr_recv = data_recv.emplace_hint(ptr_recv, key_local, std::move(ptr_local->second));
            ++ptr_local;
        }
        else
        {
            ++ptr_recv;
        }
    }
    for (; ptr_local != data_local.end(); ++ptr_local)
    {
        ptr_recv = data_recv.emplace_hint(ptr_recv, ptr_local->first, std::move(ptr_local->second));
    }
}

#endif
