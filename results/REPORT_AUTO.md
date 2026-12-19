# Evaluation Report: openpilot on Indian Roads (Auto-Generated)

> **Scope note:** Perception research only, not a vehicle-control or safety claim.
> Real roads vary frame to frame. Read `bothLanes%`, `max_drop_streak_s`,
> `edgeStd (med / p90)`, `lead_p_med`, and `cal_status` alongside visual frame inspection.

**GPU Repeatability Check:** us_la_freeway (small) max_diff=0.000000; road_guwahati (big) max_diff=0.000000 (70 frames each)

| Tier | Clip (model/conv) | Win | Scene Tags | Cal | `p / y` | `bothLanes` | Drop | `edgeStd` m/p90 | `lead` | `eng` | `ms` |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `control` | `de_a46_autobahn` (big/lhd) | w0@0s | `painted,divided,dry` | `FOE_OK` | +2.4°/+14.4° | **55.8%** | 1.5s | 1.56/2.23 | 0.22 | 0.13 | 13.7 |
| `control` | `de_a46_autobahn` (big/lhd) | w1@13s | `painted,divided,dry` | `FOE_OK` | +3.2°/+7.7° | **95.0%** | 0.1s | 2.04/2.61 | 0.08 | 0.05 | 13.8 |
| `control` | `de_a46_autobahn` (small/lhd) | w0@0s | `painted,divided,dry` | `FOE_OK` | +2.4°/+14.4° | **83.3%** | 0.3s | 1.23/1.55 | 0.26 | 0.24 | 6.5 |
| `control` | `de_a46_autobahn` (small/lhd) | w1@13s | `painted,divided,dry` | `FOE_OK` | +3.2°/+7.7° | **76.2%** | 0.5s | 1.36/1.67 | 0.26 | 0.25 | 6.5 |
| `control` | `uk_m1_motorway` (big/rhd) | w0@0s | `painted,divided,rhd_control` | `FOE_OK` | -3.7°/-5.1° | **100.0%** | 0.0s | 0.88/1.18 | 0.01 | 0.65 | 14.0 |
| `control` | `uk_m1_motorway` (big/rhd) | w1@13s | `painted,divided,rhd_control` | `FOE_OK` | -3.7°/-5.4° | **100.0%** | 0.0s | 0.77/0.96 | 0.02 | 0.59 | 13.8 |
| `control` | `uk_m1_motorway` (small/rhd) | w0@0s | `painted,divided,rhd_control` | `FOE_OK` | -3.7°/-5.1° | **100.0%** | 0.0s | 0.66/0.90 | 0.03 | 0.83 | 6.7 |
| `control` | `uk_m1_motorway` (small/rhd) | w1@13s | `painted,divided,rhd_control` | `FOE_OK` | -3.7°/-5.4° | **100.0%** | 0.0s | 0.57/0.65 | 0.07 | 0.81 | 6.7 |
| `control` | `us_la_freeway` (big/lhd) | w0@0s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -11.7°/-13.8° | **100.0%** | 0.0s | 1.29/1.64 | 0.50 | 0.18 | 13.9 |
| `control` | `us_la_freeway` (big/lhd) | w1@13s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -12.2°/-8.9° | **100.0%** | 0.0s | 0.97/1.11 | 1.00 | 0.30 | 13.8 |
| `control` | `us_la_freeway` (small/lhd) | w0@0s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -11.7°/-13.8° | **100.0%** | 0.0s | 1.17/1.78 | 0.26 | 0.39 | 6.4 |
| `control` | `us_la_freeway` (small/lhd) | w1@13s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -12.2°/-8.9° | **100.0%** | 0.0s | 1.04/1.22 | 1.00 | 0.36 | 6.5 |
| `india_hwy` | `in_nh44_night` (big/rhd) | w0@0s | `night_glare,highway,headlights` | `FOE_OK` | +0.1°/+2.0° | **0.0%** | 9.6s | 1.11/1.38 | 0.57 | 0.27 | 13.8 |
| `india_hwy` | `in_nh44_night` (big/rhd) | w1@13s | `night_glare,highway,headlights` | `FOE_OK` | -0.0°/+1.0° | **0.0%** | 9.6s | 0.90/1.05 | 0.75 | 0.63 | 13.7 |
| `india_hwy` | `in_nh44_night` (small/rhd) | w0@0s | `night_glare,highway,headlights` | `FOE_OK` | +0.1°/+2.0° | **3.3%** | 7.0s | 1.13/1.40 | 0.26 | 0.37 | 6.5 |
| `india_hwy` | `in_nh44_night` (small/rhd) | w1@13s | `night_glare,highway,headlights` | `FOE_OK` | -0.0°/+1.0° | **1.7%** | 3.4s | 0.98/1.23 | 0.59 | 0.82 | 6.4 |
| `india_hwy` | `kapi_night` (big/rhd) | w0@0s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | +1.0°/+1.7° | **97.9%** | 0.1s | 0.71/0.94 | 0.03 | 0.15 | 13.9 |
| `india_hwy` | `kapi_night` (big/rhd) | w1@33s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | -8.8°/+19.6° | **0.0%** | 8.0s | 7.47/17.91 | 0.44 | 0.23 | 13.9 |
| `india_hwy` | `kapi_night` (small/rhd) | w0@0s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | +1.0°/+1.7° | **92.1%** | 0.2s | 0.91/1.11 | 0.02 | 0.17 | 8.2 |
| `india_hwy` | `kapi_night` (small/rhd) | w1@33s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | -8.8°/+19.6° | **2.5%** | 7.3s | 4.10/9.89 | 0.21 | 0.13 | 7.9 |
| `india_hwy` | `road_guwahati` (big/rhd) | w0@165s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -3.9°/-8.2° | **96.7%** | 0.3s | 1.04/1.80 | 1.00 | 0.21 | 13.8 |
| `india_hwy` | `road_guwahati` (big/rhd) | w1@321s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -11.2°/+0.8° | **0.0%** | 8.0s | 5.20/10.09 | 0.16 | 0.18 | 13.9 |
| `india_hwy` | `road_guwahati` (small/rhd) | w0@165s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -3.9°/-8.2° | **89.2%** | 0.9s | 1.06/2.15 | 1.00 | 0.34 | 6.5 |
| `india_hwy` | `road_guwahati` (small/rhd) | w1@321s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -11.2°/+0.8° | **0.0%** | 8.0s | 3.54/7.33 | 0.59 | 0.08 | 6.4 |
| `india_urban` | `blr_city_dashcam` (big/rhd) | w0@0s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -6.4°/-2.6° | **0.0%** | 8.0s | 2.15/2.98 | 0.98 | 0.17 | 13.8 |
| `india_urban` | `blr_city_dashcam` (big/rhd) | w1@13s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -6.9°/-2.1° | **42.5%** | 3.1s | 1.39/1.67 | 1.00 | 0.34 | 13.9 |
| `india_urban` | `blr_city_dashcam` (small/rhd) | w0@0s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -6.4°/-2.6° | **3.3%** | 4.2s | 1.79/2.40 | 0.96 | 0.20 | 6.5 |
| `india_urban` | `blr_city_dashcam` (small/rhd) | w1@13s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -6.9°/-2.1° | **60.0%** | 1.3s | 1.14/1.49 | 1.00 | 0.49 | 6.5 |
| `india_urban` | `flyover_street` (big/rhd) | w0@0s | `unmarked_asphalt,slow_walking,parked_cars,oncoming_in_lane` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 2.28/4.18 | 0.69 | 0.06 | 13.9 |
| `india_urban` | `flyover_street` (small/rhd) | w0@0s | `unmarked_asphalt,slow_walking,parked_cars,oncoming_in_lane` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 1.80/2.57 | 0.67 | 0.04 | 8.2 |
| `india_urban` | `in_gurugram_city` (big/rhd) | w0@0s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -6.0°/+5.4° | **54.2%** | 0.9s | 0.81/1.22 | 0.97 | 0.05 | 13.8 |
| `india_urban` | `in_gurugram_city` (big/rhd) | w1@13s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -5.7°/+5.4° | **100.0%** | 0.0s | 0.68/0.75 | 0.85 | 0.15 | 13.7 |
| `india_urban` | `in_gurugram_city` (small/rhd) | w0@0s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -6.0°/+5.4° | **49.2%** | 3.0s | 0.69/0.81 | 0.91 | 0.11 | 6.4 |
| `india_urban` | `in_gurugram_city` (small/rhd) | w1@13s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -5.7°/+5.4° | **100.0%** | 0.0s | 0.74/0.84 | 0.77 | 0.48 | 6.4 |
| `india_urban` | `mumbai_monsoon` (big/rhd) | w0@0s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -12.0°/-4.8° | **67.9%** | 0.3s | 1.62/2.42 | 0.83 | 0.30 | 13.8 |
| `india_urban` | `mumbai_monsoon` (big/rhd) | w1@13s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -13.3°/-2.9° | **85.0%** | 0.3s | 2.25/3.57 | 0.96 | 0.26 | 13.8 |
| `india_urban` | `mumbai_monsoon` (small/rhd) | w0@0s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -12.0°/-4.8° | **53.8%** | 0.5s | 1.69/2.52 | 0.92 | 0.39 | 6.5 |
| `india_urban` | `mumbai_monsoon` (small/rhd) | w1@13s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -13.3°/-2.9° | **39.2%** | 0.9s | 2.13/3.71 | 0.95 | 0.37 | 6.5 |
| `india_extreme` | `arunachal_sela_road` (big/rhd) | w0@0s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +4.8°/-13.1° | **0.0%** | 8.0s | 8.03/13.05 | 0.48 | 0.01 | 13.8 |
| `india_extreme` | `arunachal_sela_road` (big/rhd) | w1@13s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +3.1°/-5.8° | **0.4%** | 6.4s | 7.26/12.51 | 0.49 | 0.01 | 13.8 |
| `india_extreme` | `arunachal_sela_road` (small/rhd) | w0@0s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +4.8°/-13.1° | **0.0%** | 8.0s | 6.88/10.54 | 0.37 | 0.08 | 6.4 |
| `india_extreme` | `arunachal_sela_road` (small/rhd) | w1@13s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +3.1°/-5.8° | **0.0%** | 8.0s | 4.31/8.05 | 0.50 | 0.13 | 6.5 |
| `india_extreme` | `himalaya_zojila` (big/rhd) | w0@0s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_OK` | -1.3°/+22.2° | **0.0%** | 8.0s | 5.32/8.47 | 0.95 | 0.02 | 13.9 |
| `india_extreme` | `himalaya_zojila` (big/rhd) | w1@13s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 3.33/4.66 | 0.17 | 0.01 | 14.0 |
| `india_extreme` | `himalaya_zojila` (small/rhd) | w0@0s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_OK` | -1.3°/+22.2° | **0.0%** | 8.0s | 5.04/7.01 | 0.81 | 0.11 | 27.6 |
| `india_extreme` | `himalaya_zojila` (small/rhd) | w1@13s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 5.66/7.43 | 0.30 | 0.05 | 29.4 |
| `india_extreme` | `kashmir_gulmarg_rain` (big/rhd) | w0@0s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | +0.7°/+10.7° | **0.0%** | 8.0s | 2.17/4.39 | 0.96 | 0.09 | 13.9 |
| `india_extreme` | `kashmir_gulmarg_rain` (big/rhd) | w1@13s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | +0.1°/+10.1° | **0.0%** | 8.0s | 1.05/1.43 | 0.99 | 0.15 | 13.9 |
| `india_extreme` | `kashmir_gulmarg_rain` (small/rhd) | w0@0s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | +0.7°/+10.7° | **0.0%** | 8.0s | 1.99/2.98 | 0.99 | 0.25 | 6.6 |
| `india_extreme` | `kashmir_gulmarg_rain` (small/rhd) | w1@13s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | +0.1°/+10.1° | **0.0%** | 8.0s | 1.06/1.69 | 0.96 | 0.38 | 9.3 |
| `india_extreme` | `kerala_munnar_ghat` (big/rhd) | w0@0s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -7.0°/+0.4° | **41.7%** | 3.8s | 0.72/1.81 | 0.00 | 0.19 | 13.8 |
| `india_extreme` | `kerala_munnar_ghat` (big/rhd) | w1@13s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -7.9°/-0.1° | **74.6%** | 1.8s | 0.55/2.68 | 0.00 | 0.16 | 13.9 |
| `india_extreme` | `kerala_munnar_ghat` (small/rhd) | w0@0s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -7.0°/+0.4° | **46.7%** | 3.5s | 0.68/1.57 | 0.00 | 0.29 | 6.5 |
| `india_extreme` | `kerala_munnar_ghat` (small/rhd) | w1@13s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -7.9°/-0.1° | **75.0%** | 1.5s | 0.73/1.39 | 0.00 | 0.28 | 6.5 |
| `india_extreme` | `killar_cliff` (big/rhd) | w0@0s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -4.6°/+12.3° | **0.0%** | 8.0s | 4.14/7.21 | 0.03 | 0.05 | 14.0 |
| `india_extreme` | `killar_cliff` (big/rhd) | w1@13s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -5.7°/-10.4° | **0.0%** | 8.0s | 2.09/3.40 | 0.03 | 0.04 | 14.0 |
| `india_extreme` | `killar_cliff` (small/rhd) | w0@0s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -4.6°/+12.3° | **0.0%** | 8.0s | 5.36/9.78 | 0.24 | 0.06 | 28.8 |
| `india_extreme` | `killar_cliff` (small/rhd) | w1@13s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -5.7°/-10.4° | **0.0%** | 8.0s | 1.74/3.11 | 0.05 | 0.17 | 6.5 |
| `india_extreme` | `ne_meghalaya` (big/rhd) | w0@0s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.4°/-2.3° | **3.3%** | 7.5s | 0.46/0.58 | 0.82 | 0.08 | 13.8 |
| `india_extreme` | `ne_meghalaya` (big/rhd) | w1@13s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.3°/-1.6° | **0.0%** | 8.0s | 0.73/1.11 | 1.00 | 0.10 | 13.8 |
| `india_extreme` | `ne_meghalaya` (small/rhd) | w0@0s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.4°/-2.3° | **1.7%** | 7.3s | 0.36/0.48 | 0.62 | 0.21 | 6.6 |
| `india_extreme` | `ne_meghalaya` (small/rhd) | w1@13s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.3°/-1.6° | **0.0%** | 8.0s | 0.65/0.83 | 1.00 | 0.24 | 6.6 |
| `india_extreme` | `spiti_water_crossing` (big/rhd) | w0@0s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 6.43/11.84 | 0.19 | 0.07 | 13.9 |
| `india_extreme` | `spiti_water_crossing` (big/rhd) | w1@13s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 5.84/12.10 | 0.55 | 0.05 | 14.0 |
| `india_extreme` | `spiti_water_crossing` (small/rhd) | w0@0s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 9.50/12.69 | 0.18 | 0.05 | 29.9 |
| `india_extreme` | `spiti_water_crossing` (small/rhd) | w1@13s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 8.0s | 7.57/11.07 | 0.48 | 0.06 | 29.2 |
| `india_extreme` | `wb_kalimpong_hill` (big/rhd) | w0@0s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | -0.4°/+0.3° | **1.7%** | 3.1s | 4.62/7.99 | 0.45 | 0.15 | 13.9 |
| `india_extreme` | `wb_kalimpong_hill` (big/rhd) | w1@13s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | +3.7°/-4.9° | **14.2%** | 5.7s | 4.04/7.13 | 0.73 | 0.09 | 13.9 |
| `india_extreme` | `wb_kalimpong_hill` (small/rhd) | w0@0s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | -0.4°/+0.3° | **0.4%** | 5.2s | 2.82/6.69 | 0.63 | 0.17 | 25.3 |
| `india_extreme` | `wb_kalimpong_hill` (small/rhd) | w1@13s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | +3.7°/-4.9° | **11.2%** | 5.7s | 3.10/9.55 | 0.41 | 0.10 | 28.7 |
