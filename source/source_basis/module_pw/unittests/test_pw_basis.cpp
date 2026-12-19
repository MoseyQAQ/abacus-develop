#include "source_basis/module_pw/pw_basis.h"

#include <gtest/gtest.h>

TEST(PwBasis, ShellsIndependentOfLocalSticks)
{
    ModulePW::PW_Basis pw("cpu", "double");
    pw.nx = 4;
    pw.ny = 4;
    pw.nz = 4;
    pw.fftny = 4;
    pw.GGT = ModuleBase::Matrix3(1.0, 0.0, 0.0, 0.0, 1.0 + 5e-9, 0.0, 0.0, 0.0, 1.0);
    // Sticks along +y, +x, -x and the origin. Split off +y on its own rank.
    pw.is2fftixy = new int[4]{1, 4, 12, 0};
    pw.ig2isz = new int[4]{0, 4, 8, 12};
    pw.npw = 4;
    pw.collect_uniqgg();
    ASSERT_EQ(pw.ngg, 3);
    EXPECT_EQ(pw.ig_gge0, 3);
    EXPECT_EQ(pw.gg_uniq[0], 0.0);
    EXPECT_EQ(pw.ig2igg[1], pw.ig2igg[2]);
    EXPECT_LT(pw.gg_uniq[1], pw.gg_uniq[2]);
    const double y = pw.gg_uniq[pw.ig2igg[0]];
    EXPECT_NEAR(y, pw.GGT.e22, 2e-13);

    pw.npw = 1;
    pw.collect_uniqgg();
    ASSERT_EQ(pw.ngg, 1);
    EXPECT_EQ(pw.ig_gge0, -1);
    EXPECT_EQ(pw.gg_uniq[0], y);
}
