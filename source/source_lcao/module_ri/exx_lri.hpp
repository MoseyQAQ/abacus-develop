//=======================
// AUTHOR : Peize Lin
// DATE :   2022-08-17
//=======================

#ifndef EXX_LRI_HPP
#define EXX_LRI_HPP

#include "lri_cv_tools.h"
#include "exx_lri.h"
#ifdef RI_COMPACT_STRESS
#include "exx_fold.h"
#endif
#include "exx_progress.h"
#include "real_exchange.h"
#include "hybrid_image_domain.h"
#include "source_base/parallel_reduce.h"
#include "source_base/sph_bessel_recursive.h"
#include "source_cell/unitcell.h"
#include "ri_2d_comm.h"
#include "ri_util.h"
#include "source_lcao/module_ri/exx_abfs_ctor_orbs.h"
#include "source_lcao/module_ri/exx_abfs_io.h"
#include "source_lcao/module_ri/conv_coulomb_pot_k.h"
#include "source_base/tool_title.h"
#include "source_base/timer.h"
#include "source_lcao/module_ri/mix_dmk_2d.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include "source_io/module_parameter/parameter.h"

#include <RI/distribute/Distribute_Equally.h>
#include <RI/global/Map_Operator-3.h>

#include <fstream>
#include <stdexcept>
#include <string>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

template<typename Tdata>
void Exx_LRI<Tdata>::init(const MPI_Comm &mpi_comm_in,
                          const UnitCell &ucell,
                          const K_Vectors &kv_in,
                          const LCAO_Orbitals& orb,
                          const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>& abfs_in)
{
    this->init(
        mpi_comm_in,
        ucell,
        kv_in,
        orb,
        abfs_in,
        false);
}

template <typename Tdata>
void Exx_LRI<Tdata>::init(
    const MPI_Comm &mpi_comm_in,
    const UnitCell &ucell,
    const K_Vectors &kv_in,
    const LCAO_Orbitals &orb,
    const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>> &abfs_in,
    const bool use_gpu)
{
    ModuleBase::TITLE("Exx_LRI","init");
    ModuleBase::timer::start("Exx_LRI", "init");

    this->mpi_comm = mpi_comm_in;
    this->p_kv = &kv_in;
    this->orb_cutoff_ = orb.cutoffs();

    this->lcaos = Exx_Abfs::Construct_Orbs::change_orbs( orb, this->info.kmesh_times );
    Exx_Abfs::Construct_Orbs::filter_empty_orbs(this->lcaos);

    if(abfs_in.empty())
    {
        const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>
            abfs_same_atom = Exx_Abfs::Construct_Orbs::abfs_same_atom(ucell, orb, this->lcaos, this->info.kmesh_times, this->info.pca_threshold );
        if(this->info.files_abfs.empty())
            { this->abfs = abfs_same_atom;}
        else
            { this->abfs = Exx_Abfs::IO::construct_abfs( abfs_same_atom, orb, this->info.files_abfs, this->info.kmesh_times ); 	}
    }
    else
    {
        this->abfs = abfs_in;
    }
    Exx_Abfs::Construct_Orbs::filter_empty_orbs(this->abfs);
    Exx_Abfs::Construct_Orbs::print_orbs_size(ucell, this->abfs, GlobalV::ofs_running);

    for( size_t T=0; T!=this->abfs.size(); ++T )
    {
        this->abfs_Lmax_ = std::max(this->abfs_Lmax_, static_cast<int>(this->abfs[T].size())-1);
    }

    this->exx_objs.clear();
    const auto settings = RI_Util::update_coulomb_settings(this->info.coulomb_param, ucell, this->p_kv);
    this->MGT = std::make_shared<ORB_gaunt_table>();
    this->refresh_coulomb(
        ucell,
        orb,
        settings,
        use_gpu);

    // The radial interpolation tables now own the integrals used by EXX.
    // Retain the Bessel objects for existing consumers, but release their cache.
    std::size_t workspace_bytes = 0;
    for (ModuleBase::Sph_Bessel_Recursive::D2& table : ModuleBase::Sph_Bessel_Recursive_Pool::D2::sb_pool)
    {
        workspace_bytes += table.release_workspace();
    }
    std::cout << " Bessel table workspace released (bytes): " << workspace_bytes << std::endl;

    ModuleBase::timer::end("Exx_LRI", "init");
}

template <typename Tdata>
void Exx_LRI<Tdata>::refresh_coulomb(
    const UnitCell &ucell,
    const LCAO_Orbitals &orb,
    const CoulombSettings &settings,
    const bool use_gpu)
{
    ModuleBase::TITLE("Exx_LRI", "refresh_coulomb");
    ModuleBase::timer::start("Exx_LRI", "refresh_coulomb");
#ifdef __MPI
    const Parallel_Common::SharedMemoryContext sharing(this->mpi_comm);
#else
    const Parallel_Common::SharedMemoryContext sharing;
#endif

    for (auto object = this->exx_objs.begin(); object != this->exx_objs.end();)
    {
        if (settings.count(object->first) == 0)
        {
            object = this->exx_objs.erase(object);
        }
        else
        {
            ++object;
        }
    }
    for (const auto& settings_list : settings)
    {
        const auto previous = this->coulomb_settings.find(settings_list.first);
        const bool unchanged = previous != this->coulomb_settings.end()
                               && previous->second == settings_list.second;
        if (unchanged && this->exx_objs.count(settings_list.first) != 0)
        {
            continue;
        }

        // Discard interpolation and point-value caches belonging to the old kernel.
        // In particular, reusing Matrix_Orbs maps would retain old entries inserted by init().
        this->exx_objs.erase(settings_list.first);
        auto& object = this->exx_objs[settings_list.first];
        object.abfs_ccp = Conv_Coulomb_Pot_K::cal_orbs_ccp(
            this->abfs, settings_list.second.second, this->info.ccp_rmesh_times);
        const double kernel_support = Conv_Coulomb_Pot_K::spencer_support_radius(settings_list.second.second);
        object.cv.set_orbitals(
            ucell,
            orb,
            this->lcaos,
            this->abfs,
            object.abfs_ccp,
            this->info.kmesh_times,
            this->MGT,
            settings_list.second.first,
            use_gpu,
            sharing,
            kernel_support);
        object.cv.set_info_ri(&this->info);
        if (settings_list.first == Conv_Coulomb_Pot_K::Coulomb_Method::Ewald)
        {
            const int evq_abfs_Lmax = this->abfs_Lmax_;
            object.evq.init(ucell, orb, this->mpi_comm, this->p_kv, this->lcaos, this->abfs,
                            settings_list.second.second, this->MGT, this->info.ccp_rmesh_times,
                            this->info.kmesh_times, evq_abfs_Lmax);
        }
    }
    this->coulomb_settings = settings;

    ModuleBase::timer::end("Exx_LRI", "refresh_coulomb");
}

template <typename Tdata>
void Exx_LRI<Tdata>::init_spencer(
    const MPI_Comm& mpi_comm_in,
    const UnitCell& ucell,
    const K_Vectors& kv_in,
    const LCAO_Orbitals& orb,
    const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>& abfs_in)
{
    ModuleBase::TITLE("Exx_LRI", "init_spencer");
    ModuleBase::timer::start("Exx_LRI", "init_spencer");

    this->mpi_comm = mpi_comm_in;
    this->p_kv = &kv_in;
    this->orb_cutoff_ = orb.cutoffs();

    this->lcaos = Exx_Abfs::Construct_Orbs::change_orbs(orb, this->info.kmesh_times);
    Exx_Abfs::Construct_Orbs::filter_empty_orbs(this->lcaos);

    if (abfs_in.empty())
    {
        const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>> abfs_same_atom
            = Exx_Abfs::Construct_Orbs::abfs_same_atom(
                ucell, orb, this->lcaos, this->info.kmesh_times, this->info.pca_threshold);
        if (this->info.files_abfs.empty())
            { this->abfs = abfs_same_atom; }
        else
            { this->abfs = Exx_Abfs::IO::construct_abfs(abfs_same_atom, orb, this->info.files_abfs, this->info.kmesh_times); }
    }
    else
    {
        this->abfs = abfs_in;
    }
    Exx_Abfs::Construct_Orbs::filter_empty_orbs(this->abfs);
    Exx_Abfs::Construct_Orbs::print_orbs_size(ucell, this->abfs, GlobalV::ofs_running);

    for (size_t T = 0; T != this->abfs.size(); ++T)
    {
        this->abfs_Lmax_ = std::max(this->abfs_Lmax_, static_cast<int>(this->abfs[T].size()) - 1);
    }

    this->exx_objs.clear();
    this->coulomb_settings.clear();
    this->coulomb_settings[Conv_Coulomb_Pot_K::Coulomb_Method::Center2] = std::make_pair(
            true, ExxLriDetail::build_center2_cut_coulomb_param(this->info.coulomb_param, ucell, kv_in));

    this->MGT = std::make_shared<ORB_gaunt_table>();
    const auto center2_settings = this->coulomb_settings.find(Conv_Coulomb_Pot_K::Coulomb_Method::Center2);
    if (center2_settings == this->coulomb_settings.end())
        { throw std::invalid_argument("Exx_LRI::init_spencer failed to prepare Center2 settings."); }

    this->exx_objs[Conv_Coulomb_Pot_K::Coulomb_Method::Center2].abfs_ccp = Conv_Coulomb_Pot_K::cal_orbs_ccp_spencer(
        this->abfs,
        center2_settings->second.second,
        this->info.ccp_rmesh_times);
    this->exx_objs[Conv_Coulomb_Pot_K::Coulomb_Method::Center2].cv.set_orbitals(
        ucell,
        orb,
        this->lcaos,
        this->abfs,
        this->exx_objs[Conv_Coulomb_Pot_K::Coulomb_Method::Center2].abfs_ccp,
        this->info.kmesh_times,
        this->MGT,
        center2_settings->second.first,
        false);
    this->exx_objs[Conv_Coulomb_Pot_K::Coulomb_Method::Center2].cv.set_info_ri(&this->info);

    ModuleBase::timer::end("Exx_LRI", "init_spencer");
}


namespace exx_ions
{
// The integration box is distributed without replication. If it fits inside
// one k-mesh period, no other rank can contribute to the same folded key.
template<class T>
bool unique_images(const T& box, const T& period)
{
    for (int d = 0; d < 3; ++d)
    {
        if (box[d] > period[d])
        {
            return false;
        }
    }
    return true;
}

template<class LRI, class Blocks>
Blocks screen(const LRI& lri, const Blocks& blocks, const std::vector<RI::Label::ab>& labels, double threshold)
{
    using Filter = typename std::decay<decltype(lri.filter_funcs)>::type::mapped_type;
    std::vector<Filter> filters;
    for (const auto label : labels)
    {
        filters.push_back(lri.filter_funcs.at(label));
    }
    return RI::RI_Tools::filter(blocks, filters, threshold);
}

#ifdef RI_COMPACT_STRESS
// 多像路径只对默认的最大范数筛选生效。其他筛选仍由原 LibRI 处理。
template<class Scalar, class LRI>
bool default_screening(const LRI& lri)
{
    using Label = RI::Label::ab;
    using Filter = RI::MaxBlockFilter<Scalar>;
    for (const Label label : {Label::a, Label::b, Label::a0b0})
    {
        if (!lri.filter_funcs.at(label).template target<Filter>()) return false;
    }
    return true;
}

template<class LRI, class Blocks>
void fold_geometry(const LRI& lri, Blocks& blocks, double threshold, const std::string& key)
{
    using Cell = std::array<int,3>;
    using Pack = typename std::decay<decltype(lri.data_pool)>::type::mapped_type;
    using Scalar = typename Pack::Scalar;
    using Fold = FoldedBlocks<int,Cell,Scalar>;
    const auto unit = [](int, const std::pair<int,Cell>&) { return Scalar(1); };
    Fold folded = fold_images(blocks,lri.period,threshold,false,unit);
    folded.stats.report(lri.mpi_comm,key);
    blocks.swap(folded.blocks);
}

template<class LRI, class Blocks>
void fold_derivative(LRI& lri, const UnitCell& ucell, const Blocks& dm, int dir,
                     const std::vector<RI::Label::ab>& labels, double threshold, const std::string& key)
{
    using Cell = std::array<int,3>;
    using Pack = typename std::decay<decltype(lri.data_pool)>::type::mapped_type;
    using Scalar = typename Pack::Scalar;
    using Fold = FoldedBlocks<int,Cell,Scalar>;
    const auto weight = [&](int i, const std::pair<int,Cell>& image) {
        return Scalar(LRI_CV_Tools::displacement(ucell,i,image)[dir]);
    };
    const bool stress = dir >= 0;
    Fold folded = fold_images(dm,lri.period,threshold,stress,weight);
    folded.stats.report(lri.mpi_comm,key);
    lri.set_tensors_map2(folded.blocks, labels, {{"flag_period",false},{"flag_filter",false},{"flag_comm",false}}, key);
    Pack& pack = lri.data_pool.at(key);
    pack.local_derivative = true;
    pack.stress_weights = std::move(folded.weights);
}

// Only a one-to-one image map allows storing a scalar per folded key.
// Screen the weighted block, but retain a reference to the original tensor.
template<class LRI, class Blocks>
void set_compact_stress(LRI& lri, const UnitCell& ucell, const Blocks& dm, int dir,
                        const std::vector<RI::Label::ab>& labels, double threshold,
                        const std::string& key)
{
    using namespace RI::Array_Operator;
    using Pack = typename std::decay<decltype(lri.data_pool)>::type::mapped_type;
    using Scalar = typename Pack::Scalar;
    using Filter = RI::MaxBlockFilter<Scalar>;
    bool default_filter = !labels.empty();
    for (const auto label : labels)
    {
        default_filter = default_filter && lri.filter_funcs.at(label).template target<Filter>() != nullptr;
    }
    Blocks kept;
    decltype(lri.data_pool.at(key).stress_weights) weights;
    for (const auto& row : dm)
    {
        for (const auto& block : row.second)
        {
            const auto& image = block.first;
            const auto delta = LRI_CV_Tools::displacement(ucell, row.first, image);
            const Scalar weight(delta[dir]);
            if (weight == Scalar(0) && threshold >= 0)
            {
                continue;
            }
            bool retain = false;
            if (default_filter)
            {
                retain = Filter::weighted(block.second, weight, threshold);
            }
            else
            {
                const auto weighted = block.second * weight;
                for (const auto label : labels)
                {
                    if (lri.filter_funcs.at(label)(weighted, threshold))
                    {
                        retain = true;
                        break;
                    }
                }
            }
            if (retain)
            {
                const auto folded = std::make_pair(image.first, image.second % lri.period);
                kept[row.first][folded] = block.second;
                weights[row.first][folded] = weight;
            }
        }
    }
    lri.set_tensors_map2(kept, labels, {{"flag_period", false}, {"flag_filter", false}, {"flag_comm", false}}, key);
    lri.data_pool.at(key).local_derivative = RI::MPI_Wrapper::mpi_get_size(lri.mpi_comm) > 1;
    lri.data_pool.at(key).stress_weights = std::move(weights);
}

// Compact after the Coulomb cache and unscreened gradients have been
// released. All components in a group have the same original axis.
template<class Pool>
void compact_axis(Pool& pool, const std::string& name, bool stress, int axis)
{
    using Pack = typename Pool::mapped_type;
    const std::string suffix = std::to_string(axis) + "_";
    typename Pack::DerivativeCache shared;
    pool.at(name + "s_" + suffix).compact_derivatives(shared);
    if (stress)
    {
        for (int dir = 0; dir < 3; ++dir)
        {
            pool.at(name + "Rs_" + suffix + std::to_string(dir) + "_").compact_derivatives(shared);
        }
    }
}

template<class Pool>
void compact_derivatives(Pool& pool, const std::string& name, bool stress)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        compact_axis(pool, name, stress, axis);
    }
}
#endif

// Keep the raw derivative until all its stress components have been built.
// A small force derivative may still pass the independent stress threshold.
template<class Exx, class Blocks>
void set_derivatives(Exx& exx, const UnitCell& ucell, std::array<Blocks, 3>& gradients,
                     const std::vector<RI::Label::ab>& labels, const std::string& name,
                     double grad_cut, double stress_cut, bool stress, bool unique, bool split_centres,
                     ExxProgress& progress)
{
    const bool multi = RI::MPI_Wrapper::mpi_get_size(exx.mpi_comm) > 1;
    const bool prefilter = unique && multi;
    for (int axis = 0; axis < 3; ++axis)
    {
        Blocks& dm = gradients[axis];
        const std::string suffix = std::to_string(axis) + "_";
        const auto save = [&](const Blocks& data, double threshold, const std::string& key)
        {
            if (prefilter)
            {
                const Blocks kept = screen(exx.lri, data, labels, threshold);
                exx.lri.set_tensors_map2(kept, labels, {{"flag_filter", false}, {"flag_comm", !split_centres}}, key);
#ifdef RI_COMPACT_STRESS
                exx.lri.data_pool.at(key).local_derivative = split_centres;
#endif
            }
            else
            {
                exx.lri.set_tensors_map2(data, labels, {{"threshold_filter", threshold}}, key);
            }
        };
        const std::string force_key = name + "s_" + suffix;
#ifdef RI_COMPACT_STRESS
        if (split_centres && !unique)
            fold_derivative(exx.lri, ucell, dm, -1, labels, grad_cut, force_key);
        else
#endif
            save(dm, grad_cut, force_key);
        progress.advance();
        if (stress)
        {
            for (int dir = 0; dir < 3; ++dir)
            {
                const std::string key = name + "Rs_" + suffix + std::to_string(dir) + "_";
#ifdef RI_COMPACT_STRESS
                if (split_centres && !unique)
                {
                    fold_derivative(exx.lri, ucell, dm, dir, labels, stress_cut, key);
                    progress.advance();
                    continue;
                }
                if (unique && (!multi || split_centres) && exx.lri.cal_mode == RI::LRI_Cal_Mode::GPU)
                {
                    set_compact_stress(exx.lri, ucell, dm, dir, labels, stress_cut, key);
                    progress.advance();
                    continue;
                }
#endif
                save(LRI_CV_Tools::cal_dMR(ucell, dm, dir), stress_cut, key);
                progress.advance();
            }
        }
        dm.clear();
#ifdef RI_COMPACT_STRESS
        // dC 的原始块此时已完成该轴全部筛选。dV 仍须等到 C 生成结束。
        if (split_centres && name == "dC")
        {
            compact_axis(exx.lri.data_pool, name, stress, axis);
        }
#endif
    }
}
}

template<typename Tdata>
void Exx_LRI<Tdata>::cal_exx_ions(const UnitCell& ucell,
                                  const bool write_cv)
{
    ModuleBase::TITLE("Exx_LRI","cal_exx_ions");
    ModuleBase::timer::start("Exx_LRI", "cal_exx_ions");

    // init_radial_table_ions( cal_atom_centres_core(atom_pairs_core_origin), atom_pairs_core_origin );

    // this->m_abfsabfs.init_radial_table(Rradial);
    // this->m_abfslcaos_lcaos.init_radial_table(Rradial);

    std::vector<TA> atoms(ucell.nat);
    for(int iat=0; iat<ucell.nat; ++iat)
        { atoms[iat] = iat; }
    std::map<TA,TatomR> atoms_pos;
    for(int iat=0; iat<ucell.nat; ++iat)
        { atoms_pos[iat] = RI_Util::Vector3_to_array3( ucell.atoms[ ucell.iat2it[iat] ].tau[ ucell.iat2ia[iat] ] ); }
    const std::array<TatomR,Ndim> latvec
        = {RI_Util::Vector3_to_array3(ucell.a1),
           RI_Util::Vector3_to_array3(ucell.a2),
           RI_Util::Vector3_to_array3(ucell.a3)};
    const std::array<Tcell,Ndim> period = {this->p_kv->nmp[0], this->p_kv->nmp[1], this->p_kv->nmp[2]};

    // std::max(3) for gamma_only, list_A2 should contain cell {-1,0,1}. In the future distribute will be neighbour.
    const std::array<Tcell,Ndim> period_Vs = LRI_CV_Tools::cal_latvec_range<Tcell>(1+this->info.ccp_rmesh_times, ucell, orb_cutoff_);
    const std::array<Tcell, Ndim> period_Cs = LRI_CV_Tools::cal_latvec_range<Tcell>(2, ucell, orb_cutoff_);
    const Input_para &inp = PARAM.inp;
    const bool calculate_stress = inp.cal_stress;
    const bool unfolded_td = this->info.unfold_hybrid_images && inp.esolver_type == "tddft";
    const bool cal_dCV = (inp.cal_force || calculate_stress) && !unfolded_td;
    if (unfolded_td && calculate_stress)
    {
        throw std::invalid_argument("Unfolded hybrid RI stress is not yet implemented");
    }
    const bool use_retained_images = this->info.unfold_hybrid_images && !cal_dCV;
    if (this->info.unfold_hybrid_images && cal_dCV)
    {
        // Derivatives have independent thresholds. Cover their full integration range before storing dV.
        RI_2D_Comm::ImageCell c_extent;
        RI_2D_Comm::ImageCell v_extent;
        for (int d = 0; d < 3; ++d)
        {
            c_extent[d] = period_Cs[d] / 2;
            v_extent[d] = period_Vs[d] / 2;
        }
        this->hybrid_images_period_ = RI_2D_Comm::hybrid_image_period(c_extent, v_extent);
        this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, this->hybrid_images_period_);
    }
    else
    {
        this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, period);
    }
    const bool unique_v = exx_ions::unique_images(period_Vs, this->exx_lri.lri.period);
    const bool unique_c = exx_ions::unique_images(period_Cs, this->exx_lri.lri.period);
    const int ranks = RI::MPI_Wrapper::mpi_get_size(this->mpi_comm);
    const bool multi = ranks > 1;
    bool split_centres = false;
    // cell-relax 需要更新晶格和 k 网格，保持原分配。
    const bool fixed_relax = inp.calculation == "relax" && !inp.exx_separate_loop &&
                             inp.init_chg == "atomic" && inp.init_wfc != "file" &&
                             !inp.sc_mag_switch && !inp.efield_flag && !inp.gate_flag &&
                             !inp.rpa && !inp.out_ri_cv && !inp.socket_driver && !inp.rdmft;
#ifdef RI_COMPACT_STRESS
    // 原生 LibRI 在这些标签下已经向各进程分发了完整的 C、V、D。
    // 一个中心的所有真实像由同一进程生成，折叠和筛选均在分发前完成。
    auto& lri = this->exx_lri.lri;
    const bool collinear = inp.nspin == 1 || inp.nspin == 2;
    if (RI::RealBlock::supported(ranks) && RI::MPI_Wrapper::single_node(this->mpi_comm))
    {
        const bool fold = inp.dft_functional == "hse" && exx_ions::default_screening<Tdata>(lri);
        const bool eligible = ((unique_c && unique_v) || fold) && !this->info.unfold_hybrid_images &&
                   collinear && inp.symmetry == "0" && inp.cal_force &&
                   (inp.calculation == "scf" || fixed_relax) && inp.esolver_type == "ksdft" &&
                   std::is_same<Tdata,std::complex<double>>::value && lri.cal_mode == RI::LRI_Cal_Mode::GPU &&
                   typeid(*lri.parallel) == typeid(RI::Parallel_LRI_Equally<TA,Tcell,Ndim,Tdata>) &&
                   typeid(*lri.filter_atom) == typeid(RI::Filter_Atom<TA,TAC>);
        const auto& mesh = *this->p_kv;
        const bool gamma = fold && !inp.gamma_only && mesh.is_uniform_mp() && mesh.get_nkstot_nospin() == 1 &&
                           mesh.get_nks() == inp.nspin && mesh.kvec_d.size() >= std::size_t(inp.nspin) &&
                           std::all_of(mesh.kvec_d.begin(), mesh.kvec_d.begin() + inp.nspin,
                                       [](const auto& k) { return k.x == 0 && k.y == 0 && k.z == 0; });
        split_centres = exx_ions::select_layout(lri, atoms, eligible, gamma);
    }
#endif
    const auto distribute = [&](const std::array<Tcell,Ndim>& range)
    {
        auto list = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, range, 2, false);
        if (split_centres)
        {
            // 轮流分配原子，避免同种重元素集中在一个进程。
            list.first.clear();
            for (int i = RI::MPI_Wrapper::mpi_get_rank(this->mpi_comm); i < ucell.nat; i += ranks)
            {
                list.first.push_back(i);
            }
            list.second[0] = RI::Divide_Atoms::traversal_atom_period(atoms, range);
        }
        return list;
    };
    const auto list_As_Vs = distribute(period_Vs);
    const auto list_As_Cs = distribute(period_Cs);
    const bool is_root = GlobalV::MY_RANK == 0;
    if (is_root && multi)
    {
        std::cout << " EXX nspin=" << inp.nspin << " split_centres=" << split_centres << " ranks=" << ranks
                  << " unique_c=" << unique_c << " unique_v=" << unique_v << std::endl;
    }
    std::size_t tasks = 2 * (1 + (cal_dCV ? 3 : 0) + (calculate_stress ? 9 : 0));
    for (const auto& settings : this->coulomb_settings)
    {
        tasks += list_As_Vs.first.size() * (cal_dCV ? 2 : 1);
        if (settings.second.first)
        {
            tasks += list_As_Cs.first.size();
        }
    }
    ExxProgress progress(multi ? "Init (rank 0)" : "Init", tasks, is_root);
    ExxProgress* counter = is_root ? &progress : nullptr;

    std::map<TA,std::map<TAC,RI::Tensor<Tdata>>> Vs;
    std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, Ndim>>> dVs;
    for(const auto &settings_list : this->coulomb_settings)
    {
        std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>
            Vs_temp = this->exx_objs[settings_list.first].cv.cal_Vs(ucell,
                list_As_Vs.first, list_As_Vs.second[0],
                {{"writable_Vws",true}}, counter);
        this->exx_objs[settings_list.first].cv.Vws = LRI_CV_Tools::get_CVws(ucell,Vs_temp);
        if (settings_list.first == Conv_Coulomb_Pot_K::Coulomb_Method::Ewald)
        {
            this->exx_objs[settings_list.first].evq.init_ions(ucell, period_Vs);
            const auto &coulomb_param = settings_list.second.second;
            std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_ewald;
            for(const auto &param_list : coulomb_param)
            {
                std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_ewald_temp;
                switch(param_list.first)
                {
                    case Conv_Coulomb_Pot_K::Coulomb_Type::Fock:
                    {
                        double chi = this->exx_objs[settings_list.first].evq.get_singular_chi(ucell, param_list.second, 2.0);
                        Vs_ewald_temp =  this->exx_objs[settings_list.first].evq.cal_Vs(ucell, chi, Vs_temp);
                        break;
                    }
                    default:
                    {
                        throw std::invalid_argument( std::string(__FILE__) + " line " + std::to_string(__LINE__) );
                    }
                }
                // Vs_temp cannot be covered here
                Vs_ewald = Vs_ewald.empty() ? Vs_ewald_temp : LRI_CV_Tools::add(Vs_ewald, Vs_ewald_temp);
            }
            Vs_temp = Vs_ewald;
        }
        Vs = Vs.empty() ? Vs_temp : LRI_CV_Tools::add(Vs, Vs_temp);

        if (cal_dCV)
        {
            std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, Ndim>>>
                dVs_temp = this->exx_objs[settings_list.first].cv.cal_dVs(ucell,
                    list_As_Vs.first, list_As_Vs.second[0],
                    {{"writable_dVws",true}}, counter);
            this->exx_objs[settings_list.first].cv.dVws = LRI_CV_Tools::get_dCVws(ucell,dVs_temp);
            dVs = dVs.empty() ? dVs_temp : LRI_CV_Tools::add(dVs, dVs_temp);
        }
    }
    if (write_cv && is_root)
    {
        LRI_CV_Tools::write_Vs_abf(Vs, PARAM.globalv.global_out_dir + "Vs");
    }
    const std::vector<RI::Label::ab> v_labels{RI::Label::ab::a0b0};
    if (!use_retained_images)
    {
        if (multi && unique_v)
        {
            Vs = exx_ions::screen(this->exx_lri.lri, Vs, v_labels, this->info.V_threshold);
        }
#ifdef RI_COMPACT_STRESS
        else if (split_centres)
        {
            exx_ions::fold_geometry(this->exx_lri.lri, Vs, this->info.V_threshold, "Vs_");
        }
#endif
#ifdef RI_DIRECT_GEOMETRY
        if (!split_centres || !RI::GeometryRows::install(this->exx_lri, Vs, this->info.V_threshold, RI::GeometryRows::Kind::V, fixed_relax))
#endif
        {
            this->exx_lri.set_Vs(Vs, this->info.V_threshold);
        }
        Vs.clear();
        progress.advance();
    }
    if (cal_dCV)
    {
        auto ordered = LRI_CV_Tools::change_order(std::move(dVs));
        dVs.clear();
        exx_ions::set_derivatives(this->exx_lri, ucell, ordered, v_labels, "dV",
                                  this->info.V_grad_threshold, this->info.V_grad_R_threshold,
                                  calculate_stress, unique_v, split_centres, progress);
        this->exx_lri.flag_finish.dVs = true;
        this->exx_lri.flag_finish.dVRs = calculate_stress;
    }

    std::map<TA,std::map<TAC,RI::Tensor<Tdata>>> Cs;
    std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, 3>>> dCs;
    for(const auto &settings_list : this->coulomb_settings)
    {
        if(settings_list.second.first)
        {
            std::pair<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>,
                std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, 3>>>>
                    Cs_dCs = this->exx_objs[settings_list.first].cv.cal_Cs_dCs(
                        ucell,
                        list_As_Cs.first, list_As_Cs.second[0],
                        { {"cal_dC",cal_dCV}, {"local_Cws",split_centres},
                        {"writable_Cws",true}, {"writable_dCws",true}, {"writable_Vws",false}, {"writable_dVws",false}}, counter);
            std::map<TA,std::map<TAC,RI::Tensor<Tdata>>> &Cs_temp = std::get<0>(Cs_dCs);
            Cs = Cs.empty() ? Cs_temp : LRI_CV_Tools::add(Cs, Cs_temp);

            if (cal_dCV)
            {
                std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, 3>>> &dCs_temp = std::get<1>(Cs_dCs);
                dCs = dCs.empty() ? dCs_temp : LRI_CV_Tools::add(dCs, dCs_temp);
            }
        }
    }
    if (write_cv && is_root)
    {
        LRI_CV_Tools::write_Cs_ao(Cs, PARAM.globalv.global_out_dir + "Cs");
    }
    if (use_retained_images)
    {
        RI_2D_Comm::ImageCell c_extent = RI_2D_Comm::retained_image_extent(Cs, this->info.C_threshold);
        RI_2D_Comm::ImageCell v_extent = RI_2D_Comm::retained_image_extent(Vs, this->info.V_threshold);
        for (int d = 0; d < 3; ++d)
        {
            Parallel_Reduce::reduce_max(c_extent[d]);
            Parallel_Reduce::reduce_max(v_extent[d]);
        }
        const RI_2D_Comm::ImageCell image_period = RI_2D_Comm::hybrid_image_period(c_extent, v_extent);
        if (image_period != this->hybrid_images_period_
            && RI::MPI_Wrapper::mpi_get_rank(this->mpi_comm) == 0)
        {
            std::cout << "RI_HYBRID_IMAGE_PERIOD " << image_period[0] << " " << image_period[1]
                      << " " << image_period[2] << " physical_mesh " << period[0] << " " << period[1]
                      << " " << period[2] << std::endl;
        }
        this->hybrid_images_period_ = image_period;
        this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, this->hybrid_images_period_);
        this->exx_lri.set_Vs(Vs, this->info.V_threshold);
        progress.advance();
    }
    // C generation is the last user of the raw integral caches. LibRI keeps
    // the retained tensors alive through shared ownership or MPI copies.
    for (auto& object : this->exx_objs)
    {
        object.second.cv.clear_cache();
    }
#ifdef RI_COMPACT_STRESS
    // C 已经用完 Vws、dVws。先释放库仑积分的复数副本，再接收其他进程的 C。
    if (split_centres)
    {
        auto& pool = this->exx_lri.lri.data_pool;
        pool.at("Vs_").compact_geometry();
        if (cal_dCV)
        {
            exx_ions::compact_derivatives(pool, "dV", calculate_stress);
        }
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
    }
#endif
    const std::vector<RI::Label::ab> c_labels{RI::Label::ab::a, RI::Label::ab::b};
    if (multi && unique_c)
    {
        Cs = exx_ions::screen(this->exx_lri.lri, Cs, c_labels, this->info.C_threshold);
    }
#ifdef RI_COMPACT_STRESS
    else if (split_centres)
    {
        exx_ions::fold_geometry(this->exx_lri.lri, Cs, this->info.C_threshold, "Cs_");
    }
#endif
#ifdef RI_DIRECT_GEOMETRY
    if (!split_centres || !RI::GeometryRows::install(this->exx_lri, Cs, this->info.C_threshold, RI::GeometryRows::Kind::C, fixed_relax))
#endif
    {
        this->exx_lri.set_Cs(Cs, this->info.C_threshold);
    }
    Cs.clear();
#ifdef RI_COMPACT_STRESS
    if ((!multi || split_centres) && this->exx_lri.lri.cal_mode == RI::LRI_Cal_Mode::GPU)
    {
        auto& pool = this->exx_lri.lri.data_pool;
        pool.at("Cs_").split_centres = split_centres;
        pool.at("Cs_").compact_geometry();
        if (!split_centres)
        {
            pool.at("Vs_").compact_geometry();
            if (cal_dCV && unique_v)
            {
                exx_ions::compact_derivatives(pool, "dV", calculate_stress);
            }
        }
    }
#endif
    progress.advance();
    if (cal_dCV)
    {
        auto ordered = LRI_CV_Tools::change_order(std::move(dCs));
        dCs.clear();
        exx_ions::set_derivatives(this->exx_lri, ucell, ordered, c_labels, "dC",
                                  this->info.C_grad_threshold, this->info.C_grad_R_threshold,
                                  calculate_stress, unique_c, split_centres, progress);
#ifdef RI_COMPACT_STRESS
        if (unique_c && !multi && this->exx_lri.lri.cal_mode == RI::LRI_Cal_Mode::GPU)
        {
            exx_ions::compact_derivatives(this->exx_lri.lri.data_pool, "dC", calculate_stress);
        }
#endif
        this->exx_lri.flag_finish.dCs = true;
        this->exx_lri.flag_finish.dCRs = calculate_stress;
    }
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
    progress.finish();
    ModuleBase::timer::end("Exx_LRI", "cal_exx_ions");
}

    #if 0
    template <typename Tdata>
    void Exx_LRI<Tdata>::cal_cut_coulomb_cs(
        std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Vs_cut,
        std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Cs,
        const UnitCell& ucell,
        const bool write_cv)
{
    ModuleBase::TITLE("Exx_LRI", "cal_cut_coulomb_cs");
    ModuleBase::timer::start("Exx_LRI", "cal_cut_coulomb_cs");

    std::vector<TA> atoms(ucell.nat);
    for(int iat=0; iat<ucell.nat; ++iat)
        atoms[iat] = iat;
    std::map<TA,TatomR> atoms_pos;
    for(int iat=0; iat<ucell.nat; ++iat)
        atoms_pos[iat] = RI_Util::Vector3_to_array3( ucell.atoms[ucell.iat2it[iat]].tau[ucell.iat2ia[iat]] );
    const std::array<TatomR,Ndim> latvec
        = {RI_Util::Vector3_to_array3(ucell.a1),
           RI_Util::Vector3_to_array3(ucell.a2),
           RI_Util::Vector3_to_array3(ucell.a3)};
    const std::array<Tcell,Ndim> period = {this->p_kv->nmp[0], this->p_kv->nmp[1], this->p_kv->nmp[2]};

    this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, period);

    // std::max(3) for gamma_only, list_A2 should contain cell {-1,0,1}. In the future distribute will be neighbour.
    const std::array<Tcell, Ndim> period_Vs
        = LRI_CV_Tools::cal_latvec_range<Tcell>(1 + this->info.ccp_rmesh_times, ucell, orb_cutoff_);
    const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA,std::array<Tcell,Ndim>>>>>
        list_As_Vs = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Vs, 2, false);

    std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, Ndim>>> dVs;
    for(const auto &settings_list : this->coulomb_settings)
    {
        if(!settings_list.second.first) continue;
        std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>
            Vs_temp = this->exx_objs[settings_list.first].cv.cal_Vs(ucell,
                list_As_Vs.first, list_As_Vs.second[0],
                {{"writable_Vws",true}});
        this->exx_objs[settings_list.first].cv.Vws = LRI_CV_Tools::get_CVws(ucell,Vs_temp);

        // ======rotate ABFs begin======
        int flag = 0;
        for (const auto& IJRc: this->exx_objs[settings_list.first].cv.Vws)
        {
            const TA& I = IJRc.first;
            const auto& JRc = IJRc.second;
            for (const auto& JRc_tensor: JRc)
            {
                const TA& J = JRc_tensor.first;
                const auto Rc = JRc_tensor.second;
                for (const auto& Rc_tensor: Rc)
                {
                    const auto& R = Rc_tensor.first;
                    flag += 1;
                }
            }
        }
        std::cout << "Coulomb: number of atom-pairs inside atomic overlap is " << flag << ". " << std::endl;
        if (this->info.coul_moment == true)
        {
            double hf_Rcut = std::pow(0.75 * this->p_kv->get_nkstot_nospin() * ucell.omega / (ModuleBase::PI), 1.0 / 3.0);
            // To cal Cs, we still cal all Vs(R) in r space
            // moment_abfs->cal_VR(ucell,
            //					 this->abfs,
            //					 list_As_Vs,
            //					 orb_cutoff_,
            //					 hf_Rcut,
            //					 this->exx_objs[settings_list.first].cv,
            //					 Vs_cut);
            delete moment_abfs;
            moment_abfs = nullptr;
            malloc_trim(0);
        }

        flag = 0;
        for (const auto& IJRc: this->exx_objs[settings_list.first].cv.Vws)
        {
            const auto& JRc = IJRc.second;
            for (const auto& JRc_tensor: JRc)
            {
                const auto Rc = JRc_tensor.second;
                for (const auto& Rc_tensor: Rc)
                {
                    flag += 1;
                }
            }
        }
        std::cout << "Coulomb: number of all atom-pairs is " << flag << ". " << std::endl;
        // ======rotate ABFs end======
        
        Vs_cut = Vs.empty() ? Vs_temp : LRI_CV_Tools::add(Vs_cut, Vs_temp);

        if(PARAM.inp.cal_force || PARAM.inp.cal_stress)
        {
            std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, Ndim>>>
                dVs_temp = this->exx_objs[settings_list.first].cv.cal_dVs(ucell,
                    list_As_Vs.first, list_As_Vs.second[0],
                    {{"writable_dVws",true}});
            this->exx_objs[settings_list.first].cv.dVws = LRI_CV_Tools::get_dCVws(ucell,dVs_temp);
            dVs = dVs.empty() ? dVs_temp : LRI_CV_Tools::add(dVs, dVs_temp);
        }
    }

    if (write_cv && GlobalV::MY_RANK == 0)
    {
        LRI_CV_Tools::write_Vs_abf(Vs_cut, PARAM.globalv.global_out_dir + "Vs_cut");
    }
    this->exx_lri.set_Vs(std::move(Vs_cut), this->info.V_threshold);

    if(PARAM.inp.cal_force || PARAM.inp.cal_stress)
    {
        std::map<TA,std::map<TAC,std::array<RI::Tensor<Tdata>,Ndim>>> dVs
            = this->exx_objs[coulomb_method].cv.cal_dVs(ucell,
                list_As_Vs.first, list_As_Vs.second[0],
                {{"writable_dVws",true}});
        this->exx_objs[coulomb_method].cv.dVws = LRI_CV_Tools::get_dCVws(ucell,dVs);

        std::array<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>,Ndim> dVs_order
            = LRI_CV_Tools::change_order(std::move(dVs));
        this->exx_lri.set_dVs(std::move(dVs_order), this->info.V_grad_threshold);
        if(PARAM.inp.cal_stress)
        {
            std::array<std::array<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>,3>,3> dVRs
                = LRI_CV_Tools::cal_dMRs(ucell,dVs_order);
            this->exx_lri.set_dVRs(std::move(dVRs), this->info.V_grad_R_threshold);
        }
    }

    const std::array<Tcell,Ndim> period_Cs = LRI_CV_Tools::cal_latvec_range<Tcell>(2, ucell,orb_cutoff_);
    const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA,std::array<Tcell,Ndim>>>>>
        list_As_Cs = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Cs, 2, false);
    std::pair<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>,
              std::map<TA,std::map<TAC,std::array<RI::Tensor<Tdata>,3>>>>
        Cs_dCs = this->exx_objs[coulomb_method].cv.cal_Cs_dCs(ucell,
            list_As_Cs.first, list_As_Cs.second[0],
            {{"cal_dC",PARAM.inp.cal_force||PARAM.inp.cal_stress},
             {"writable_Cws",true},
             {"writable_dCws",true},
             {"writable_Vws",false},
             {"writable_dVws",false}});
    Cs = std::get<0>(Cs_dCs);
    this->exx_objs[coulomb_method].cv.Cws = LRI_CV_Tools::get_CVws(ucell,Cs);
    if(write_cv && GlobalV::MY_RANK==0)
    {
        LRI_CV_Tools::write_Cs_ao(Cs, PARAM.globalv.global_out_dir + "Cs");
    }
    this->exx_lri.set_Cs(Cs, this->info.C_threshold);

    if(PARAM.inp.cal_force || PARAM.inp.cal_stress)
    {
        std::map<TA,std::map<TAC,std::array<RI::Tensor<Tdata>,3>>>& dCs = std::get<1>(Cs_dCs);
        this->exx_objs[coulomb_method].cv.dCws = LRI_CV_Tools::get_dCVws(ucell,dCs);
        std::array<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>,Ndim> dCs_order
            = LRI_CV_Tools::change_order(std::move(dCs));
        this->exx_lri.set_dCs(std::move(dCs_order), this->info.C_grad_threshold);
        if(PARAM.inp.cal_stress)
        {
            std::array<std::array<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>,3>,3> dCRs
                = LRI_CV_Tools::cal_dMRs(ucell,dCs_order);
            this->exx_lri.set_dCRs(std::move(dCRs), this->info.C_grad_R_threshold);
        }
    }
    ModuleBase::timer::end("Exx_LRI", "cal_cut_coulomb_cs");
}

template <typename Tdata>
void Exx_LRI<Tdata>::cal_ewald_coulomb(
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Vs_full,
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Cs,
    const UnitCell& ucell,
    const bool write_cv)
{
    ModuleBase::TITLE("Exx_LRI", "cal_ewald_coulomb");
    ModuleBase::timer::start("Exx_LRI", "cal_ewald_coulomb");

    std::vector<TA> atoms(ucell.nat);
    for (int iat = 0; iat < ucell.nat; ++iat)
        atoms[iat] = iat;
    std::map<TA, TatomR> atoms_pos;
    for (int iat = 0; iat < ucell.nat; ++iat)
        atoms_pos[iat] = RI_Util::Vector3_to_array3(ucell.atoms[ucell.iat2it[iat]].tau[ucell.iat2ia[iat]]);
    const std::array<TatomR, Ndim> latvec = {
        RI_Util::Vector3_to_array3(ucell.a1),
        RI_Util::Vector3_to_array3(ucell.a2),
        RI_Util::Vector3_to_array3(ucell.a3)};
    const std::array<Tcell, Ndim> period = {this->p_kv->nmp[0], this->p_kv->nmp[1], this->p_kv->nmp[2]};

    this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, period);

    // std::max(3) for gamma_only, list_A2 should contain cell {-1,0,1}. In the future distribute will be neighbour.
    const std::array<Tcell, Ndim> period_Vs
        = LRI_CV_Tools::cal_latvec_range<Tcell>(1 + this->info.ccp_rmesh_times, ucell, orb_cutoff_);
    const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA, std::array<Tcell, Ndim>>>>> list_As_Vs
        = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Vs, 2, false);

    std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, Ndim>>> dVs;
    for (const auto& settings_list: this->coulomb_settings)
    {
        if (!settings_list.second.first)
            continue;
        std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_temp
            = this->exx_objs[settings_list.first].cv.cal_Vs(
                ucell,
                list_As_Vs.first,
                list_As_Vs.second[0],
                {{"writable_Vws", true}});
        this->exx_objs[settings_list.first].cv.Vws = LRI_CV_Tools::get_CVws(ucell, Vs_temp);

        // ======rotate ABFs begin======
        int flag = 0;
        for (const auto& IJRc: this->exx_objs[settings_list.first].cv.Vws)
        {
            const TA& I = IJRc.first;
            const auto& JRc = IJRc.second;
            for (const auto& JRc_tensor: JRc)
            {
                const TA& J = JRc_tensor.first;
                const auto Rc = JRc_tensor.second;
                for (const auto& Rc_tensor: Rc)
                {
                    const auto& R = Rc_tensor.first;
                    flag += 1;
                }
            }
        }
        std::cout << "Coulomb: number of atom-pairs inside atomic overlap is " << flag << ". " << std::endl;
        if (this->info.coul_moment == true)
        {
            double hf_Rcut = std::pow(0.75 * this->p_kv->get_nkstot_nospin() * ucell.omega / (ModuleBase::PI), 1.0 / 3.0);
            // To cal Cs, we still cal all Vs(R) in r space
            // moment_abfs->cal_VR(ucell,
            //					 this->abfs,
            //					 list_As_Vs,
            //					 orb_cutoff_,
            //					 hf_Rcut,
            //					 this->exx_objs[settings_list.first].cv,
            //					 Vs_full);
            delete moment_abfs;
            moment_abfs = nullptr;
            malloc_trim(0);
        }

        flag = 0;
        for (const auto& IJRc: this->exx_objs[settings_list.first].cv.Vws)
        {
            const auto& JRc = IJRc.second;
            for (const auto& JRc_tensor: JRc)
            {
                const auto Rc = JRc_tensor.second;
                for (const auto& Rc_tensor: Rc)
                {
                    flag += 1;
                }
            }
        }
        std::cout << "Coulomb: number of all atom-pairs is " << flag << ". " << std::endl;
        // ======rotate ABFs end======

        if (settings_list.first == Conv_Coulomb_Pot_K::Coulomb_Method::Ewald)
        {
            this->exx_objs[settings_list.first].evq.init_ions(ucell, period_Vs);
            const auto& coulomb_param = settings_list.second.second;
            std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_ewald;
            for (const auto& param_list: coulomb_param)
            {
                std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_ewald_temp;
                switch (param_list.first)
                {
                case Conv_Coulomb_Pot_K::Coulomb_Type::Fock: {
                    double chi
                        = this->exx_objs[settings_list.first].evq.get_singular_chi(ucell, param_list.second, 2.0);
                    Vs_ewald_temp = this->exx_objs[settings_list.first].evq.cal_Vs(ucell, chi, Vs_temp);
                    break;
                }
                default: {
                    throw std::invalid_argument(std::string(__FILE__) + " line " + std::to_string(__LINE__));
                }
                }
                // Vs_temp cannot be covered here
                Vs_ewald = Vs_ewald.empty() ? Vs_ewald_temp : LRI_CV_Tools::add(Vs_ewald, Vs_ewald_temp);
            }
            Vs_temp = Vs_ewald;
        }

        Vs_full = Vs.empty() ? Vs_temp : LRI_CV_Tools::add(Vs_full, Vs_temp);
    }

    if (write_cv && GlobalV::MY_RANK == 0)
    {
        LRI_CV_Tools::write_Vs_abf(Vs_full, PARAM.globalv.global_out_dir + "Vs_full");
    }
    // this->exx_lri.set_Vs(std::move(Vs_full), this->info.V_threshold);

    // const std::array<Tcell,Ndim> period_Cs = LRI_CV_Tools::cal_latvec_range<Tcell>(2, ucell,orb_cutoff_);
    // const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA,std::array<Tcell,Ndim>>>>>
    // 	list_As_Cs = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Cs, 2, false);
    // std::pair<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>,
    // 		  std::map<TA,std::map<TAC,std::array<RI::Tensor<Tdata>,3>>>>
    // 	Cs_dCs = this->exx_objs[coulomb_method].cv.cal_Cs_dCs(ucell,
    // 		list_As_Cs.first, list_As_Cs.second[0],
    // 		{{"cal_dC",PARAM.inp.cal_force||PARAM.inp.cal_stress},
    // 		 {"writable_Cws",true},
    // 		 {"writable_dCws",true},
    // 		 {"writable_Vws",false},
    // 		 {"writable_dVws",false}});
    // Cs = std::get<0>(Cs_dCs);
    // this->exx_objs[coulomb_method].cv.Cws = LRI_CV_Tools::get_CVws(ucell,Cs);
    // if(write_cv && GlobalV::MY_RANK==0)
    // {
    // 	LRI_CV_Tools::write_Cs_ao(Cs, PARAM.globalv.global_out_dir + "Cs");
    // }
    // this->exx_lri.set_Cs(Cs, this->info.C_threshold);
    ModuleBase::timer::end("Exx_LRI", "cal_ewald_coulomb");
}
    #endif

template <typename Tdata>
void Exx_LRI<Tdata>::cal_cut_coulomb_cs(
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Vs_cut,
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Cs,
    const UnitCell& ucell,
    const bool write_cv)
{
    ModuleBase::TITLE("Exx_LRI", "cal_cut_coulomb_cs");
    ModuleBase::timer::start("Exx_LRI", "cal_cut_coulomb_cs");

    std::vector<TA> atoms(ucell.nat);
    for (int iat = 0; iat < ucell.nat; ++iat)
    {
        atoms[iat] = iat;
    }
    std::map<TA, TatomR> atoms_pos;
    for (int iat = 0; iat < ucell.nat; ++iat)
    {
        atoms_pos[iat] = RI_Util::Vector3_to_array3(ucell.atoms[ucell.iat2it[iat]].tau[ucell.iat2ia[iat]]);
    }
    const std::array<TatomR, Ndim> latvec = {
        RI_Util::Vector3_to_array3(ucell.a1),
        RI_Util::Vector3_to_array3(ucell.a2),
        RI_Util::Vector3_to_array3(ucell.a3)};
    const std::array<Tcell, Ndim> period = {this->p_kv->nmp[0], this->p_kv->nmp[1], this->p_kv->nmp[2]};

    this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, period);

    const auto center2_method = Conv_Coulomb_Pot_K::Coulomb_Method::Center2;
    auto center2_obj_it = this->exx_objs.find(center2_method);
    if (center2_obj_it == this->exx_objs.end())
    {
        throw std::invalid_argument(std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }

    const std::array<Tcell, Ndim> period_Vs
        = LRI_CV_Tools::cal_latvec_range<Tcell>(1 + this->info.ccp_rmesh_times, ucell, orb_cutoff_);
    const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA, std::array<Tcell, Ndim>>>>> list_As_Vs
        = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Vs, 2, false);

    Vs_cut = center2_obj_it->second.cv.cal_Vs(
        ucell,
        list_As_Vs.first,
        list_As_Vs.second[0],
        {{"writable_Vws", true}});
    center2_obj_it->second.cv.Vws = LRI_CV_Tools::get_CVws(ucell, Vs_cut);
    if (write_cv && GlobalV::MY_RANK == 0)
    {
        LRI_CV_Tools::write_Vs_abf(Vs_cut, PARAM.globalv.global_out_dir + "Vs_cut");
    }
    this->exx_lri.set_Vs(Vs_cut, this->info.V_threshold);

    const std::array<Tcell, Ndim> period_Cs = LRI_CV_Tools::cal_latvec_range<Tcell>(2, ucell, orb_cutoff_);
    const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA, std::array<Tcell, Ndim>>>>> list_As_Cs
        = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Cs, 2, false);
    std::pair<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>,
              std::map<TA, std::map<TAC, std::array<RI::Tensor<Tdata>, 3>>>>
        Cs_dCs = center2_obj_it->second.cv.cal_Cs_dCs(
            ucell,
            list_As_Cs.first,
            list_As_Cs.second[0],
            {{"cal_dC", false},
             {"writable_Cws", true},
             {"writable_dCws", true},
             {"writable_Vws", false},
             {"writable_dVws", false}});
    Cs = std::get<0>(Cs_dCs);
    center2_obj_it->second.cv.Cws = LRI_CV_Tools::get_CVws(ucell, Cs);
    if (write_cv && GlobalV::MY_RANK == 0)
    {
        LRI_CV_Tools::write_Cs_ao(Cs, PARAM.globalv.global_out_dir + "Cs");
    }
    this->exx_lri.set_Cs(Cs, this->info.C_threshold);

    ModuleBase::timer::end("Exx_LRI", "cal_cut_coulomb_cs");
}

template <typename Tdata>
void Exx_LRI<Tdata>::cal_ewald_coulomb(
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Vs_full,
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>& Cs,
    const UnitCell& ucell,
    const bool write_cv)
{
    ModuleBase::TITLE("Exx_LRI", "cal_ewald_coulomb");
    ModuleBase::timer::start("Exx_LRI", "cal_ewald_coulomb");

    std::vector<TA> atoms(ucell.nat);
    for (int iat = 0; iat < ucell.nat; ++iat)
    {
        atoms[iat] = iat;
    }
    std::map<TA, TatomR> atoms_pos;
    for (int iat = 0; iat < ucell.nat; ++iat)
    {
        atoms_pos[iat] = RI_Util::Vector3_to_array3(ucell.atoms[ucell.iat2it[iat]].tau[ucell.iat2ia[iat]]);
    }
    const std::array<TatomR, Ndim> latvec = {
        RI_Util::Vector3_to_array3(ucell.a1),
        RI_Util::Vector3_to_array3(ucell.a2),
        RI_Util::Vector3_to_array3(ucell.a3)};
    const std::array<Tcell, Ndim> period = {this->p_kv->nmp[0], this->p_kv->nmp[1], this->p_kv->nmp[2]};

    this->exx_lri.set_parallel(this->mpi_comm, atoms_pos, latvec, period);

    const std::array<Tcell, Ndim> period_Vs
        = LRI_CV_Tools::cal_latvec_range<Tcell>(1 + this->info.ccp_rmesh_times, ucell, orb_cutoff_);
    const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA, std::array<Tcell, Ndim>>>>> list_As_Vs
        = RI::Distribute_Equally::distribute_atoms_periods(this->mpi_comm, atoms, period_Vs, 2, false);

    for (const auto& settings_list : this->coulomb_settings)
    {
        std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_temp
            = this->exx_objs[settings_list.first].cv.cal_Vs(
                ucell,
                list_As_Vs.first,
                list_As_Vs.second[0],
                {{"writable_Vws", true}});
        this->exx_objs[settings_list.first].cv.Vws = LRI_CV_Tools::get_CVws(ucell, Vs_temp);

        if (settings_list.first == Conv_Coulomb_Pot_K::Coulomb_Method::Ewald)
        {
            this->exx_objs[settings_list.first].evq.init_ions(ucell, period_Vs);
            std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_ewald;
            for (const auto& param_list : settings_list.second.second)
            {
                std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> Vs_ewald_temp;
                switch (param_list.first)
                {
                case Conv_Coulomb_Pot_K::Coulomb_Type::Fock:
                {
                    double chi = this->exx_objs[settings_list.first].evq.get_singular_chi(ucell, param_list.second, 2.0);
                    Vs_ewald_temp = this->exx_objs[settings_list.first].evq.cal_Vs(ucell, chi, Vs_temp);
                    break;
                }
                default:
                {
                    throw std::invalid_argument(std::string(__FILE__) + " line " + std::to_string(__LINE__));
                }
                }
                Vs_ewald = Vs_ewald.empty() ? Vs_ewald_temp : LRI_CV_Tools::add(Vs_ewald, Vs_ewald_temp);
            }
            Vs_temp = Vs_ewald;
        }

        Vs_full = Vs_full.empty() ? Vs_temp : LRI_CV_Tools::add(Vs_full, Vs_temp);
    }

    if (write_cv && GlobalV::MY_RANK == 0)
    {
        LRI_CV_Tools::write_Vs_abf(Vs_full, PARAM.globalv.global_out_dir + "Vs_full");
    }

    Cs.clear();
    ModuleBase::timer::end("Exx_LRI", "cal_ewald_coulomb");
}

template<typename Tdata>
void Exx_LRI<Tdata>::cal_exx_elec(const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& Ds,
    const UnitCell& ucell,
    const Parallel_Orbitals& pv,
    const ModuleSymmetry::Symmetry_rotation* p_symrot)
{
    ModuleBase::TITLE("Exx_LRI","cal_exx_elec");
    ModuleBase::timer::start("Exx_LRI", "cal_exx_elec");
#ifdef __GPU_RI
    if (exx_lri.lri.cal_mode == RI::LRI_Cal_Mode::GPU)
    {
        cuda_pool_.retain();
    }
#endif

    const std::vector<std::tuple<std::set<TA>, std::set<TA>>> judge
        = RI_2D_Comm::get_2D_judge(ucell, pv.para_2d());

    if(p_symrot)
        { this->exx_lri.set_symmetry(true, p_symrot->get_irred_sector()); }
    else
        { this->exx_lri.set_symmetry(false, {}); }

    // (nspin=4) the spinor H(R) rotation mixes the 4 spin channels, so they cannot be rotated
    // independently in the per-spin loop below; hand off to the SOC implementation.
    if (p_symrot && PARAM.inp.nspin == 4)
    {
        this->cal_exx_elec_soc(Ds, ucell, judge, p_symrot);
        this->exx_lri.set_symmetry(false, {});
        ModuleBase::timer::end("Exx_LRI", "cal_exx_elec");
        return;
    }

    this->Hexxs.resize(PARAM.inp.nspin);
    this->Eexx = 0;
    for(int is=0; is<PARAM.inp.nspin; ++is)
    {
        const std::string suffix = ((PARAM.inp.cal_force || PARAM.inp.cal_stress) ? std::to_string(is) : "");

        this->exx_lri.set_Ds(Ds[is], this->info.dm_threshold, suffix);
#if defined(__GPU_RI) && defined(__DDLA_RI) && defined(RI_REAL_BLOCK_REDUCTION)
        if (!p_symrot && !this->info.unfold_hybrid_images
            && exx_real::deliver(this->exx_lri,suffix,judge[is],this->Hexxs[is]))
        {
            this->Eexx += std::real(this->exx_lri.energy);
            post_process_Hexx(this->Hexxs[is]);
            continue;
        }
#endif
        this->exx_lri.cal_Hs({ "","",suffix });

        if (this->info.unfold_hybrid_images)
        {
            RI_2D_Comm::decode_hybrid_images(this->exx_lri.Hs, this->hybrid_images_period_);
        }

        if (!p_symrot)
        {
            bool distributed = false;
#ifdef RI_REAL_BLOCK_REDUCTION
            if (this->exx_lri.lri.data_pool.at("Ds_" + suffix).split_centres)
            {
                distributed = RI::RealBlock::distribute(this->mpi_comm, this->exx_lri.Hs, this->Hexxs[is],
                                                        ucell.nat, this->exx_lri.period, judge[is]);
            }
#endif
            if (!distributed)
            {
                this->Hexxs[is] = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                    this->mpi_comm, this->exx_lri.Hs, std::get<0>(judge[is]), std::get<1>(judge[is]));
            }
        }
        else
        {
            // reduce but not repeat
            auto Hs_a2D = this->exx_lri.post_2D.set_tensors_map2(this->exx_lri.Hs);
            // rotate locally without repeat
            Hs_a2D = p_symrot->restore_HR(ucell.symm, ucell.atoms, ucell.iat2it, 'H', Hs_a2D);
            // cal energy using full Hs without repeat
            this->exx_lri.energy = this->exx_lri.post_2D.cal_energy(
                this->exx_lri.post_2D.saves["Ds_" + suffix],
                this->exx_lri.post_2D.set_tensors_map2(Hs_a2D));
            // get repeated full Hs for abacus
            this->Hexxs[is] = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                this->mpi_comm, std::move(Hs_a2D), std::get<0>(judge[is]), std::get<1>(judge[is]));
        }
        this->Eexx += std::real(this->exx_lri.energy);
        post_process_Hexx(this->Hexxs[is]);
    }
    this->Eexx = post_process_Eexx(this->Eexx);
    this->exx_lri.set_symmetry(false, {});
    ModuleBase::timer::end("Exx_LRI", "cal_exx_elec");
}

template<typename Tdata>
void Exx_LRI<Tdata>::cal_exx_elec_soc(
    const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& Ds,
    const UnitCell& ucell,
    const std::vector<std::tuple<std::set<TA>, std::set<TA>>>& judge,
    const ModuleSymmetry::Symmetry_rotation* p_symrot)
{
    ModuleBase::TITLE("Exx_LRI", "cal_exx_elec_soc");
    this->Hexxs.resize(PARAM.inp.nspin);   // nspin==4
    this->Eexx = 0;

    // pass 1: compute the irreducible-sector Hs of all 4 spin channels.
    // distinct suffix per channel keeps all 4 "Ds_*" saves alive for the energy in pass 3.
    std::array<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>, 4> Hs_irr;
    std::array<std::string, 4> suffix;
    for (int is = 0; is < 4; ++is)
    {
        suffix[is] = std::to_string(is);
        this->exx_lri.set_Ds(Ds[is], this->info.dm_threshold, suffix[is]);
        this->exx_lri.cal_Hs({ "","",suffix[is] });
        Hs_irr[is] = this->exx_lri.post_2D.set_tensors_map2(this->exx_lri.Hs);
    }

    // pass 2: spinor-coupled rotation of the 4 channels from the irreducible sector to the full BZ
    std::array<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>, 4> Hs_full =
        p_symrot->restore_HR_nspin4(ucell.symm, ucell.atoms, ucell.iat2it, 'H', Hs_irr);

    // pass 3: per-channel energy (full Hs, no repeat), then gather the repeated full Hs for abacus
    for (int is = 0; is < 4; ++is)
    {
        this->exx_lri.energy = this->exx_lri.post_2D.cal_energy(
            this->exx_lri.post_2D.saves["Ds_" + suffix[is]],
            this->exx_lri.post_2D.set_tensors_map2(Hs_full[is]));
        this->Hexxs[is] = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
            this->mpi_comm, std::move(Hs_full[is]), std::get<0>(judge[is]), std::get<1>(judge[is]));
        this->Eexx += std::real(this->exx_lri.energy);
        post_process_Hexx(this->Hexxs[is]);
    }
    this->Eexx = post_process_Eexx(this->Eexx);
}

template<typename Tdata>
void Exx_LRI<Tdata>::post_process_Hexx( std::map<TA, std::map<TAC, RI::Tensor<Tdata>>> &Hexxs_io ) const
{
    ModuleBase::TITLE("Exx_LRI","post_process_Hexx");
    constexpr Tdata frac = -1 * 2;								// why?	Hartree to Ry?
    const std::function<void(RI::Tensor<Tdata>&)>
        multiply_frac = [&frac](RI::Tensor<Tdata> &t)
        { t = t*frac; };
    RI::Map_Operator::for_each( Hexxs_io, multiply_frac );
}

template<typename Tdata>
double Exx_LRI<Tdata>::post_process_Eexx(const double& Eexx_in) const
{
    ModuleBase::TITLE("Exx_LRI","post_process_Eexx");
    const double SPIN_multiple = std::map<int, double>{ {1,2}, {2,1}, {4,1} }.at(PARAM.inp.nspin);				// why?
    const double frac = -SPIN_multiple;
    return frac * Eexx_in;
}

/*
post_process_old
{
    // D
    const std::map<int,double> SPIN_multiple = {{1,0.5}, {2,1}, {4,1}};							// ???
    DR *= SPIN_multiple.at(NSPIN);

    // H
    HR *= -2;

    // E
    const std::map<int,double> SPIN_multiple = {{1,2}, {2,1}, {4,1}};							// ???
    energy *= SPIN_multiple.at(PARAM.inp.nspin);			// ?
    energy /= 2;					// /2 for Ry
}
*/

template<typename Tdata>
void Exx_LRI<Tdata>::cal_exx_force(const int& nat)
{
    ModuleBase::TITLE("Exx_LRI","cal_exx_force");
    ModuleBase::timer::start("Exx_LRI", "cal_exx_force");

    this->force_exx.create(nat, Ndim);
    const int& nspin = PARAM.inp.nspin;
    for(int is=0; is<nspin; ++is)
    {
        this->exx_lri.cal_force({"","",std::to_string(is),"",""});
        for(std::size_t idim=0; idim<Ndim; ++idim) {
            for(const auto &force_item : this->exx_lri.force[idim]) {
                this->force_exx(force_item.first, idim) += std::real(force_item.second);
                    } 		}
    }
    // SPIN_multiple cancels the one in `split_m2D_ktoR`, which are 0.5*0.5 at nspin=1.
    // but only u-u and d-d pairs of Ds has contribution, so here's 2 instead of 4.
    // And -2 is the same as post_process_Hexx (which didn't act on Hs)
    const double SPIN_multiple = std::map<int,double>{{1,2}, {2,1}, {4,1}}.at(nspin);
    const double frac = -2 * SPIN_multiple;
    this->force_exx *= frac;
    ModuleBase::timer::end("Exx_LRI", "cal_exx_force");
}


template<typename Tdata>
void Exx_LRI<Tdata>::cal_exx_stress(const double& omega, const double& lat0)
{
    ModuleBase::TITLE("Exx_LRI","cal_exx_stress");
    ModuleBase::timer::start("Exx_LRI", "cal_exx_stress");

    this->stress_exx.create(Ndim, Ndim);
    for(int is=0; is<PARAM.inp.nspin; ++is)
    {
        this->exx_lri.cal_stress({"","",std::to_string(is),"",""});
        for(std::size_t idim0=0; idim0<Ndim; ++idim0) {
            for(std::size_t idim1=0; idim1<Ndim; ++idim1) {
                this->stress_exx(idim0,idim1) += std::real(this->exx_lri.stress(idim0,idim1));
                } 	}
    }

    const double SPIN_multiple = std::map<int,double>{{1,2}, {2,1}, {4,1}}.at(PARAM.inp.nspin);				// why?
    const double frac = 2 * SPIN_multiple / omega * lat0;		// why?
    this->stress_exx *= frac;

    ModuleBase::timer::end("Exx_LRI", "cal_exx_stress");
}


/*
template<typename Tdata>
std::vector<std::vector<int>> Exx_LRI<Tdata>::get_abfs_nchis() const
{
    std::vector<std::vector<int>> abfs_nchis;
    for (const auto& abfs_T : this->abfs)
    {
        std::vector<int> abfs_nchi_T;
        for (const auto& abfs_L : abfs_T)
            { abfs_nchi_T.push_back(abfs_L.size()); }
        abfs_nchis.push_back(abfs_nchi_T);
    }
    return abfs_nchis;
}
*/

#endif
