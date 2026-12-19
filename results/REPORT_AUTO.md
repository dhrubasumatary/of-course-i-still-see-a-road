# Evaluation Report: openpilot on Indian Roads (Auto-Generated)

> **Scope note:** Perception research only, not a vehicle-control or safety claim.
> Real roads vary frame to frame. Read `bothLanes%`, `max_drop_streak_s`,
> `edgeStd (med / p90)`, `lead_p_med`, and `cal_status` alongside visual frame inspection.

**GPU Repeatability Check:** `us_la_freeway` (small) max_diff=`0.000000` (70 frames @ 20Hz); `us_la_freeway` (big) max_diff=`0.000000` (70 frames @ 20Hz)

| Tier | Clip (model/conv) | Win | Scene Tags | Cal | `p / y` | `bothLanes` | Drop | `edgeStd` m/p90 | `lead` | `eng` | `ms` |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `control` | `de_a46_autobahn` (big/lhd) | w0@0s | `painted,divided,dry` | `FOE_OK` | +3.3°/+13.6° | **72.5%** | 0.8s | 1.74/2.45 | 0.18 | 0.10 | 32.9 |
| `control` | `de_a46_autobahn` (big/lhd) | w1@12s | `painted,divided,dry` | `FOE_OK` | +4.4°/-0.0° | **80.8%** | 0.8s | 1.31/2.24 | 0.64 | 0.06 | 38.9 |
| `control` | `de_a46_autobahn` (small/lhd) | w0@0s | `painted,divided,dry` | `FOE_OK` | +3.3°/+13.6° | **71.2%** | 0.9s | 1.17/1.84 | 0.29 | 0.26 | 6.6 |
| `control` | `de_a46_autobahn` (small/lhd) | w1@12s | `painted,divided,dry` | `FOE_OK` | +4.4°/-0.0° | **25.4%** | 5.5s | 1.43/1.95 | 0.92 | 0.51 | 6.6 |
| `control` | `uk_m1_motorway` (big/rhd) | w0@0s | `painted,divided,rhd_control` | `FOE_OK` | -3.7°/-5.0° | **100.0%** | 0.0s | 0.79/1.10 | 0.01 | 0.54 | 37.3 |
| `control` | `uk_m1_motorway` (big/rhd) | w1@12s | `painted,divided,rhd_control` | `FOE_OK` | -3.6°/-5.6° | **100.0%** | 0.0s | 0.70/0.84 | 0.02 | 0.56 | 39.6 |
| `control` | `uk_m1_motorway` (small/rhd) | w0@0s | `painted,divided,rhd_control` | `FOE_OK` | -3.7°/-5.0° | **100.0%** | 0.0s | 0.64/0.80 | 0.09 | 0.77 | 6.7 |
| `control` | `uk_m1_motorway` (small/rhd) | w1@12s | `painted,divided,rhd_control` | `FOE_OK` | -3.6°/-5.6° | **100.0%** | 0.0s | 0.50/0.59 | 0.09 | 0.81 | 6.6 |
| `control` | `us_la_freeway` (big/lhd) | w0@0s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -12.0°/-13.6° | **92.1%** | 0.7s | 1.50/1.86 | 0.79 | 0.26 | 35.5 |
| `control` | `us_la_freeway` (big/lhd) | w1@12s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -12.0°/-8.8° | **100.0%** | 0.0s | 0.95/1.18 | 1.00 | 0.30 | 35.5 |
| `control` | `us_la_freeway` (small/lhd) | w0@0s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -12.0°/-13.6° | **83.8%** | 0.7s | 1.44/2.00 | 0.50 | 0.43 | 6.5 |
| `control` | `us_la_freeway` (small/lhd) | w1@12s | `painted,divided,dry,sky_heavy_mount` | `FOE_OK` | -12.0°/-8.8° | **100.0%** | 0.0s | 0.97/1.33 | 1.00 | 0.31 | 6.6 |
| `india_hwy` | `in_nh44_night` (big/rhd) | w0@0s | `night_glare,highway,headlights` | `FOE_OK` | +0.0°/+2.0° | **0.0%** | 12.0s | 0.98/1.31 | 0.72 | 0.37 | 40.2 |
| `india_hwy` | `in_nh44_night` (big/rhd) | w1@12s | `night_glare,highway,headlights` | `FOE_OK` | +0.1°/+1.8° | **3.8%** | 5.5s | 0.88/1.05 | 0.86 | 0.67 | 41.0 |
| `india_hwy` | `in_nh44_night` (small/rhd) | w0@0s | `night_glare,highway,headlights` | `FOE_OK` | +0.0°/+2.0° | **0.8%** | 8.3s | 1.06/1.41 | 0.33 | 0.53 | 6.7 |
| `india_hwy` | `in_nh44_night` (small/rhd) | w1@12s | `night_glare,highway,headlights` | `FOE_OK` | +0.1°/+1.8° | **0.4%** | 8.7s | 1.12/1.39 | 0.68 | 0.83 | 6.6 |
| `india_hwy` | `kapi_night` (big/rhd) | w0@0s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | +0.8°/+1.1° | **98.3%** | 0.1s | 0.66/0.90 | 0.07 | 0.21 | 35.1 |
| `india_hwy` | `kapi_night` (big/rhd) | w1@32s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | -9.4°/+18.7° | **0.0%** | 12.0s | 5.15/17.37 | 0.36 | 0.25 | 43.3 |
| `india_hwy` | `kapi_night` (small/rhd) | w0@0s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | +0.8°/+1.1° | **86.2%** | 0.3s | 0.87/1.05 | 0.04 | 0.19 | 9.2 |
| `india_hwy` | `kapi_night` (small/rhd) | w1@32s | `painted,divided,rain_wet,night_glare,camera_rotates_late` | `FOE_OK` | -9.4°/+18.7° | **3.3%** | 7.8s | 3.23/10.21 | 0.21 | 0.17 | 8.8 |
| `india_hwy` | `road_guwahati` (big/rhd) | w0@165s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -3.9°/-8.4° | **68.8%** | 2.1s | 1.10/2.45 | 1.00 | 0.20 | 18.1 |
| `india_hwy` | `road_guwahati` (big/rhd) | w1@321s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -10.6°/+8.7° | **0.0%** | 11.9s | 9.68/10.25 | 0.21 | 0.09 | 13.7 |
| `india_hwy` | `road_guwahati` (small/rhd) | w0@165s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -3.9°/-8.4° | **52.5%** | 5.1s | 1.08/2.51 | 1.00 | 0.27 | 6.6 |
| `india_hwy` | `road_guwahati` (small/rhd) | w1@321s | `painted,divided,road_paint_text,mixed_traffic` | `FOE_OK` | -10.6°/+8.7° | **0.0%** | 11.9s | 6.26/6.71 | 0.22 | 0.06 | 6.6 |
| `india_urban` | `blr_city_dashcam` (big/rhd) | w0@0s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -6.4°/-2.0° | **7.5%** | 9.9s | 1.57/2.84 | 0.99 | 0.20 | 39.2 |
| `india_urban` | `blr_city_dashcam` (big/rhd) | w1@12s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -7.0°/-1.9° | **47.5%** | 1.2s | 1.34/1.88 | 0.99 | 0.37 | 35.8 |
| `india_urban` | `blr_city_dashcam` (small/rhd) | w0@0s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -6.4°/-2.0° | **0.8%** | 11.1s | 1.56/2.12 | 0.99 | 0.23 | 6.6 |
| `india_urban` | `blr_city_dashcam` (small/rhd) | w1@12s | `unmarked_sections,elevated_pillar,mixed_traffic,auto_rickshaw` | `FOE_OK` | -7.0°/-1.9° | **57.5%** | 1.5s | 1.27/1.66 | 1.00 | 0.47 | 6.6 |
| `india_urban` | `flyover_street` (big/rhd) | w0@0s | `unmarked_asphalt,slow_walking,parked_cars,oncoming_in_lane` | `FOE_OK` | +1.9°/+4.7° | **0.0%** | 12.0s | 3.76/5.99 | 0.83 | 0.04 | 15.6 |
| `india_urban` | `flyover_street` (small/rhd) | w0@0s | `unmarked_asphalt,slow_walking,parked_cars,oncoming_in_lane` | `FOE_OK` | +1.9°/+4.7° | **0.0%** | 12.0s | 2.80/4.49 | 0.55 | 0.03 | 13.2 |
| `india_urban` | `in_gurugram_city` (big/rhd) | w0@0s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -5.9°/+5.3° | **43.3%** | 5.5s | 0.80/1.03 | 0.94 | 0.08 | 37.0 |
| `india_urban` | `in_gurugram_city` (big/rhd) | w1@12s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -5.7°/+6.0° | **100.0%** | 0.0s | 0.69/0.76 | 0.87 | 0.28 | 38.4 |
| `india_urban` | `in_gurugram_city` (small/rhd) | w0@0s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -5.9°/+5.3° | **46.7%** | 3.3s | 0.61/0.73 | 0.90 | 0.18 | 6.5 |
| `india_urban` | `in_gurugram_city` (small/rhd) | w1@12s | `divided,mixed_traffic,dashcam` | `FOE_OK` | -5.7°/+6.0° | **100.0%** | 0.0s | 0.73/0.83 | 0.80 | 0.57 | 6.6 |
| `india_urban` | `mumbai_monsoon` (big/rhd) | w0@0s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -12.2°/-5.4° | **65.4%** | 0.3s | 1.90/2.79 | 0.85 | 0.28 | 40.5 |
| `india_urban` | `mumbai_monsoon` (big/rhd) | w1@12s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -12.8°/-3.6° | **75.4%** | 0.2s | 2.17/3.10 | 0.99 | 0.23 | 41.2 |
| `india_urban` | `mumbai_monsoon` (small/rhd) | w0@0s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -12.2°/-5.4° | **53.8%** | 0.5s | 1.89/3.19 | 0.95 | 0.38 | 6.5 |
| `india_urban` | `mumbai_monsoon` (small/rhd) | w1@12s | `rain_wet,wipers,spray,overcast` | `FOE_OK` | -12.8°/-3.6° | **37.1%** | 1.4s | 2.04/3.62 | 0.95 | 0.39 | 6.6 |
| `india_extreme` | `arunachal_sela_road` (big/rhd) | w0@0s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +3.6°/-12.8° | **0.0%** | 12.0s | 7.50/12.55 | 0.56 | 0.01 | 41.0 |
| `india_extreme` | `arunachal_sela_road` (big/rhd) | w1@12s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +4.3°/+2.0° | **4.6%** | 6.4s | 5.21/9.96 | 0.56 | 0.03 | 41.0 |
| `india_extreme` | `arunachal_sela_road` (small/rhd) | w0@0s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +3.6°/-12.8° | **0.0%** | 12.0s | 6.83/9.90 | 0.34 | 0.09 | 6.8 |
| `india_extreme` | `arunachal_sela_road` (small/rhd) | w1@12s | `night,dense_fog,in_cabin_pov,unmarked` | `FOE_OK` | +4.3°/+2.0° | **0.0%** | 12.0s | 4.51/9.53 | 0.49 | 0.11 | 6.4 |
| `india_extreme` | `himalaya_zojila` (big/rhd) | w0@0s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_OK` | -0.8°/+22.5° | **0.0%** | 12.0s | 5.87/9.21 | 0.93 | 0.01 | 41.5 |
| `india_extreme` | `himalaya_zojila` (big/rhd) | w1@12s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_REJECTED` | -4.0°/+0.0° | **0.4%** | 11.6s | 3.75/5.41 | 0.19 | 0.01 | 41.8 |
| `india_extreme` | `himalaya_zojila` (small/rhd) | w0@0s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_OK` | -0.8°/+22.5° | **0.0%** | 12.0s | 5.41/7.51 | 0.77 | 0.08 | 6.4 |
| `india_extreme` | `himalaya_zojila` (small/rhd) | w1@12s | `gravel_cliff,no_markings,no_guardrail,convoy` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 12.0s | 5.14/7.04 | 0.37 | 0.05 | 6.5 |
| `india_extreme` | `kashmir_gulmarg_rain` (big/rhd) | w0@0s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | -0.9°/+13.0° | **0.0%** | 12.0s | 2.13/3.35 | 0.90 | 0.09 | 13.8 |
| `india_extreme` | `kashmir_gulmarg_rain` (big/rhd) | w1@12s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | +0.1°/-0.6° | **0.4%** | 10.3s | 0.72/1.15 | 1.00 | 0.12 | 40.3 |
| `india_extreme` | `kashmir_gulmarg_rain` (small/rhd) | w0@0s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | -0.9°/+13.0° | **0.0%** | 12.0s | 2.26/3.41 | 0.81 | 0.25 | 6.5 |
| `india_extreme` | `kashmir_gulmarg_rain` (small/rhd) | w1@12s | `unmarked_asphalt,rain_wet,guardrail,oncoming_in_lane` | `FOE_OK` | +0.1°/-0.6° | **2.5%** | 9.8s | 0.78/1.60 | 1.00 | 0.33 | 6.5 |
| `india_extreme` | `kerala_munnar_ghat` (big/rhd) | w0@0s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -6.4°/-1.2° | **45.8%** | 3.9s | 0.79/1.78 | 0.00 | 0.12 | 14.0 |
| `india_extreme` | `kerala_munnar_ghat` (big/rhd) | w1@12s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -7.9°/+3.2° | **41.0%** | 4.5s | 1.15/5.22 | 0.00 | 0.13 | 13.8 |
| `india_extreme` | `kerala_munnar_ghat` (small/rhd) | w0@0s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -6.4°/-1.2° | **54.2%** | 3.5s | 0.61/1.42 | 0.00 | 0.24 | 6.5 |
| `india_extreme` | `kerala_munnar_ghat` (small/rhd) | w1@12s | `painted,hairpin,winding_ghat,guardrail` | `FOE_OK` | -7.9°/+3.2° | **38.1%** | 3.3s | 0.86/3.88 | 0.01 | 0.35 | 6.5 |
| `india_extreme` | `killar_cliff` (big/rhd) | w0@0s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -5.4°/+3.9° | **0.0%** | 12.0s | 1.95/3.66 | 0.01 | 0.12 | 35.7 |
| `india_extreme` | `killar_cliff` (big/rhd) | w1@12s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -5.3°/-10.1° | **0.0%** | 12.0s | 1.61/2.98 | 0.01 | 0.05 | 21.8 |
| `india_extreme` | `killar_cliff` (small/rhd) | w0@0s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -5.4°/+3.9° | **0.0%** | 12.0s | 3.76/6.74 | 0.04 | 0.14 | 6.6 |
| `india_extreme` | `killar_cliff` (small/rhd) | w1@12s | `gravel_cliff,no_markings,narrow_cliff,no_guardrail` | `FOE_OK` | -5.3°/-10.1° | **0.0%** | 12.0s | 1.48/5.28 | 0.03 | 0.19 | 6.5 |
| `india_extreme` | `ne_meghalaya` (big/rhd) | w0@0s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.3°/-2.6° | **1.2%** | 11.8s | 0.47/5.05 | 0.88 | 0.08 | 38.8 |
| `india_extreme` | `ne_meghalaya` (big/rhd) | w1@12s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.4°/-3.1° | **0.4%** | 6.2s | 0.66/0.90 | 1.00 | 0.12 | 14.2 |
| `india_extreme` | `ne_meghalaya` (small/rhd) | w0@0s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.3°/-2.6° | **2.9%** | 11.4s | 0.41/5.23 | 0.76 | 0.21 | 6.5 |
| `india_extreme` | `ne_meghalaya` (small/rhd) | w1@12s | `unmarked_asphalt,hill_road,rural` | `FOE_OK` | -10.4°/-3.1° | **0.0%** | 12.0s | 0.64/0.93 | 1.00 | 0.25 | 6.6 |
| `india_extreme` | `spiti_water_crossing` (big/rhd) | w0@0s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 12.0s | 6.19/13.55 | 0.17 | 0.09 | 40.8 |
| `india_extreme` | `spiti_water_crossing` (big/rhd) | w1@12s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 12.0s | 6.71/13.86 | 0.35 | 0.09 | 41.2 |
| `india_extreme` | `spiti_water_crossing` (small/rhd) | w0@0s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 12.0s | 9.02/13.28 | 0.25 | 0.06 | 6.6 |
| `india_extreme` | `spiti_water_crossing` (small/rhd) | w1@12s | `water_crossing,gravel_cliff,no_markings,offroad` | `FOE_REJECTED` | -4.0°/+0.0° | **0.0%** | 12.0s | 9.16/15.66 | 0.33 | 0.08 | 6.8 |
| `india_extreme` | `wb_kalimpong_hill` (big/rhd) | w0@0s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | -0.6°/+0.7° | **1.2%** | 6.5s | 4.67/8.70 | 0.30 | 0.10 | 41.1 |
| `india_extreme` | `wb_kalimpong_hill` (big/rhd) | w1@12s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | +2.7°/+6.1° | **12.1%** | 9.9s | 3.61/9.50 | 0.15 | 0.07 | 41.1 |
| `india_extreme` | `wb_kalimpong_hill` (small/rhd) | w0@0s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | -0.6°/+0.7° | **0.0%** | 12.0s | 2.89/7.52 | 0.55 | 0.19 | 6.5 |
| `india_extreme` | `wb_kalimpong_hill` (small/rhd) | w1@12s | `wet_asphalt,edge_line,hairpin,hill_road` | `FOE_OK` | +2.7°/+6.1° | **12.1%** | 9.8s | 4.65/14.59 | 0.14 | 0.10 | 6.5 |
