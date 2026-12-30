#include <gtest/gtest.h>
#include "scene/sceneSerializer.h"
#include "scene/lightingJson.h"
#include "core/atmosphere.h"
#include <entt/entt.hpp>
using core::SceneSerializer;

TEST(EnvironmentLighting, PresetsPersistEditedValuesAndKeepBudgets) {
    for (int preset=1;preset<=5;++preset) {
        LightingSettings prior;
        prior.resolution=1024;
        prior.updateBudget=17;
        prior.probeMemoryMB=3;
        prior.cine.volumeSteps=13;
        auto s=core::readLighting({{"environment",{{"preset",preset},{"phase",.24},
            {"moonLighting",false},{"moonVisible",true},{"zenith",{.3,.2,.1}}}}},prior);
        EXPECT_TRUE(s.environment.enabled);
        EXPECT_TRUE(s.cine.atmosphere);
        EXPECT_FALSE(s.environment.moonLighting);
        EXPECT_TRUE(s.environment.moonVisible);
        EXPECT_FLOAT_EQ(s.environment.phase,.24f);
        EXPECT_FLOAT_EQ(s.environment.zenith[1],.2f);
        EXPECT_EQ(s.resolution,1024);
        EXPECT_EQ(s.updateBudget,17);
        EXPECT_EQ(s.probeMemoryMB,3);
        EXPECT_EQ(s.cine.volumeSteps,13);
        s.elevation=18;
        entt::registry edited,reopened;
        edited.ctx().insert_or_assign(s);
        ASSERT_TRUE(SceneSerializer::fromJson(reopened, SceneSerializer::toJson(edited)));
        const auto saved=core::writeLighting(reopened.ctx().get<LightingSettings>());
        EXPECT_FALSE(saved.at("environment").contains("preset"));
        EXPECT_EQ(saved,core::writeLighting(s));
    }
}

TEST(EnvironmentLighting, LegacyDefaultsAndPartialCommandsAreBounded) {
    auto s=core::readLighting({{"azimuth",20}});
    EXPECT_FALSE(s.environment.enabled);
    DirectX::XMFLOAT4 packed[8]{};
    prepareEnvironment(s,packed);
    EXPECT_EQ(packed[0].x,0.f);
    EXPECT_EQ(packed[0].z,0.f);
    EXPECT_EQ(packed[2].w,0.f);
    const auto zenith=s.environment.zenith;
    s=core::readLighting({{"environment",{{"preset",8},{"bounce",1e30},{"phase",3},
        {"zenith",{.5,"bad",0}},{"stars",-100},{"moonVisible","yes"},{"moonDiameter",0}}}},s);
    EXPECT_EQ(s.azimuth,20.f);
    EXPECT_FALSE(s.environment.enabled);
    EXPECT_EQ(s.environment.bounce,2);
    EXPECT_EQ(s.environment.phase,1.f);
    EXPECT_EQ(s.environment.stars,0.f);
    EXPECT_EQ(s.environment.zenith,zenith);
    EXPECT_EQ(s.environment.moonDiameter,.1f);
}

TEST(EnvironmentLighting, LensFlareIsOptionalBoundedAndPersistent) {
    auto s=core::readLighting({{"environment",{{"preset",2}}}});
    EXPECT_FALSE(s.cine.flare);
    s=core::readLighting({{"cine",{{"flare",true},{"flareIntensity",.52},{"flareAperture",2},
        {"flareLength",0},{"flareFalloff",.6},{"flareDispersion",10},{"flareGhosts",.7},{"flareStreak",.4}}}},s);
    EXPECT_TRUE(s.cine.flare);
    EXPECT_EQ(s.cine.flareAperture,3);
    EXPECT_FLOAT_EQ(s.cine.flareLength,.1f);
    EXPECT_FLOAT_EQ(s.cine.flareIntensity,.52f);
    EXPECT_FLOAT_EQ(s.cine.flareDispersion,1.f);
    EXPECT_FLOAT_EQ(s.cine.flareFalloff,.6f);
    EXPECT_FLOAT_EQ(s.cine.flareGhosts,.7f);
    EXPECT_FLOAT_EQ(s.cine.flareStreak,.4f);
    auto saved=core::writeLighting(s);
    EXPECT_EQ(saved,core::writeLighting(core::readLighting(saved)));
}

TEST(EnvironmentLighting, NightGradeFollowsSolarElevationAndSurvivesSceneReload) {
    auto s=core::readLighting({{"environment",{{"preset",4}}}});
    EXPECT_FALSE(s.cine.nightGrade);
    s=core::readLighting({{"cine",{{"nightGrade",true},{"nightMix",.8},{"nightEV",4},
        {"nightContrast",0},{"nightSaturation",.5},{"nightShadows",{.5,.7,1}},{"nightMidtones",{.8,.85,1}}}}},s);
    EXPECT_TRUE(s.cine.nightGrade);
    EXPECT_FLOAT_EQ(s.cine.nightEV,3.f);
    EXPECT_FLOAT_EQ(s.cine.nightContrast,.65f);
    EXPECT_FLOAT_EQ(s.cine.nightSaturation,.5f);
    EXPECT_FLOAT_EQ(s.cine.nightShadows[1],.7f);
    EXPECT_FLOAT_EQ(s.cine.nightMidtones[0],.8f);
    EXPECT_FLOAT_EQ(s.cine.nightMix*s.nightWeight(),.8f);
    s.elevation=-3;
    EXPECT_FLOAT_EQ(s.cine.nightMix*s.nightWeight(),.4f);
    s.elevation=2;
    EXPECT_FLOAT_EQ(s.cine.nightMix*s.nightWeight(),0.f);
    entt::registry edited,reopened;
    edited.ctx().insert_or_assign(s);
    ASSERT_TRUE(SceneSerializer::fromJson(reopened,SceneSerializer::toJson(edited)));
    EXPECT_EQ(core::writeLighting(s),core::writeLighting(reopened.ctx().get<LightingSettings>()));
}

TEST(EnvironmentLighting, LunarDiskAndIrradianceAreIndependent) {
    LightingSettings s;
    s.applyEnvironment(4);
    auto& e=s.environment;
    e.moonAzimuth=90;
    e.moonElevation=30;
    e.phase=.5f;
    e.moonVisible=false;
    DirectX::XMFLOAT4 packed[8]{};
    prepareEnvironment(s,packed);
    EXPECT_TRUE(s.moonCastsShadows());
    EXPECT_EQ(packed[0].y,1.f);
    EXPECT_NEAR(packed[1].x,0.f,.0001f);
    EXPECT_NEAR(packed[1].y,.5f,.0001f);
    EXPECT_NEAR(packed[1].z,.8660254f,.0001f);
    EXPECT_FLOAT_EQ(packed[2].w,.5f*e.moonIntensity);
    EXPECT_EQ(packed[6].z,0.f);
    e.moonLighting=false;
    e.moonVisible=true;
    prepareEnvironment(s,packed);
    EXPECT_FALSE(s.moonCastsShadows());
    EXPECT_EQ(packed[2].w,0.f);
    EXPECT_GT(packed[6].z,0.f);
    e.moonLighting=true;
    e.moonElevation=-10;
    prepareEnvironment(s,packed);
    EXPECT_FALSE(s.moonCastsShadows());
    EXPECT_EQ(packed[2].w,0.f);
    EXPECT_EQ(packed[6].z,0.f);
}

TEST(EnvironmentLighting, TwilightIsMonotoneAndNoSolarLightSurvivesAtNight) {
    LightingSettings s;
    s.applyEnvironment(1);
    float previous=0;
    for (int i=30;i>=-120;--i) {
        s.elevation=i*.1f;
        float weight=s.nightWeight();
        EXPECT_GE(weight,previous);
        EXPECT_LT(weight-previous,.016f);
        previous=weight;
    }
    EXPECT_EQ(previous,1.f);
    for (bool physical : {false,true}) {
        s.cine.atmosphere=physical;
        DirectX::XMFLOAT4 cine[24]{},sun{1,1,1,1},sky{1,1,1,1};
        prepareAtmosphere(s,0,0,cine,sun,sky);
        EXPECT_EQ(sun.x+sun.y+sun.z,0.f);
        EXPECT_GT(sky.z,sky.x);
        EXPECT_GT(sky.z,0.f);
    }
}

TEST(EnvironmentLighting, GroundHemisphereIsBoundedAndDoesNotEnableLegacyScenes) {
    auto s=core::readLighting({{"environment",{{"groundBounce",3}}}});
    DirectX::XMFLOAT4 v[8]{};
    prepareEnvironment(s,v);
    EXPECT_EQ(v[7].y,0.f);
    EXPECT_EQ(s.environment.groundBounce,1.f);
    s.environment.enabled=true;
    s.environment.groundBounce=.17f;
    auto roundTrip=core::readLighting(core::writeLighting(s));
    prepareEnvironment(roundTrip,v);
    EXPECT_FLOAT_EQ(v[7].y,.17f);
}
