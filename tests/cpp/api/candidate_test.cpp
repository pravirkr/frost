
#include <catch2/catch_test_macros.hpp>

#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>

using frost::SizeType;
using frost::search::are_coincident;
using frost::search::Giant;

TEST_CASE("are_coincident rejects candidates too far apart in DM or "
          "filter index",
          "[giant_finder]") {
    Giant a;
    a.samp_idx   = 500;
    a.filter_idx = 0;
    a.dm_idx     = 10;

    Giant far_dm  = a;
    far_dm.dm_idx = 20;
    CHECK_FALSE(are_coincident(a, far_dm, 5, 1, 2));

    Giant far_filter      = a;
    far_filter.filter_idx = 5;
    CHECK_FALSE(are_coincident(a, far_filter, 5, 1, 2));
}

TEST_CASE("coincidence keeps copied extents in different planes apart",
          "[clustering]") {
    Giant a, b;
    a.snr = b.snr = 10.0F;
    a.chan_end = b.chan_end = 7;
    b.plane                 = 1;
    CHECK_FALSE(are_coincident(a, b, 3, 3, 200));
    b.plane = a.plane;
    CHECK(are_coincident(a, b, 3, 3, 200));
}

TEST_CASE("giant_boxcar_width never shifts by the type width",
          "[search][robust]") {
    Giant g;
    g.filter_idx = 3;
    CHECK(frost::search::giant_boxcar_width(g) == 8);
    g.filter_width = 24;
    CHECK(frost::search::giant_boxcar_width(g) == 24);
    g.filter_width = 0;
    g.filter_idx   = 200; // hand-built or corrupt: must saturate, not be UB
    CHECK(frost::search::giant_boxcar_width(g) ==
          (SizeType{1} << ((sizeof(SizeType) * 8) - 1)));
}
