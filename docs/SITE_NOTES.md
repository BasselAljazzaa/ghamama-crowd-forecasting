# Site notes: the plaza around Masjid Al-Ghamama (from Google Earth / Street View captures, Nov 19)

> The photos and satellite captures these notes refer to are not included in this repository (they come from Google Earth / Street View). The text is kept because it explains the camera-pole hypothesis used in the analysis.

**Organisers' overview (image 33):** "13 CCTV cameras on the plaza around Masjid Al-Ghamama, about 500 m from the
Prophet's Mosque … The plaza fills and empties around the five daily prayers, as worshippers walk to and from the
Haram." Location: 24°27'57.4"N 39°36'24.2"E. In image 01, the scale bar is 10 m.

## Layout (north is up in 01 / 02)
| side | what is there | role in the flow |
|---|---|---|
| E / NE (≈100–150 m to the umbrella plazas; the Haram buildings further) | the Haram's western plazas with umbrellas (02, 04, 06, 09, 32) | destination before a prayer, source after |
| N / NNW (≈60 m) | Masjid Abu Bakr; then Masjid Ali (NW, ≈150 m), with its own open plaza and benches (12–14, 16, 17) | ziyarah stops; a second N–S path |
| W / SW / S | a belt of hotels: Taiba Madinah (curved, SW, adjacent), Dar Al-Salam, Wardat Al-Saada, Manazil Al-Taqwa, Sama Al-Masi… (08, 10, 18, 24, 26) | source before a prayer, destination after |
| SE | a road, the entrance of the lower Haram parking (Parking 2), and the Seerah exhibition / museum building (red roofs, 02, 07) | a second source (buses, cars) |
| the mosque | a rectangular black-stone building with domes, inside a circular plaza; the arcade (riwaq) with the doors faces the Haram / N side (05, 15, 21); a single minaret at the NW corner | visitors and guided groups (uniformed groups in 15, 29) |

**A CCTV pole** carries about 4 camera heads pointing in different directions (03).
- **Corrected location** (Nov 19, from the minimap in 03 and my later capture): it stands on the mosque's **north side, near the NW corner**, in a small fenced grass patch next to the "Masjid Al-Musalla (Al-Ghamama)" information sign.
- **It is not at the NE corner.** In 03 the camera looks W / NW towards Masjid Abu Bakr (the conical minaret) and the blue-facade hotels; in 04 the same sign is seen looking E towards the umbrellas.
- It is a plain dark pole, not one of the ornate lamp posts with yellow globes.

Construction barriers and fenced grass (2024 images: 07–11) channel people onto paved strips along the mosque's walls
and towards the umbrellas.

## The expected physics
- **Before a prayer:** hotels / parking (W, SW, S, SE) → across the circular plaza → the umbrella plazas (E / NE).
- **After the salam:** the reverse. The exit wave reaches the cameras nearest the Haram first.
- **Walking speed** is about 60–80 m/min in a crowd, so 100 m ≈ 1.5 min. A lag of several minutes means a longer path or a queue.

## First data check (training full days)
- **Mean count per minute:** A 212, F 134, D 27, C 26, B 23, H 15, G 8. E has a huge level with NaNs; I–M are almost never recorded on the train days.
- **Pairs that move together at lag 0:** A–E (corr of minute changes 0.80 before / 0.94 after the prayers), A–F and E–F (0.55 / 0.74). They are probably the same main path, or overlapping views of the open plaza.
- **B–G** are a pair (0.47 / 0.53).
- **After the prayers (adhan+15 … +60)**, A / E / F lead. D follows by about 4 min (corr 0.45–0.51), H by 2–6, B by 5–8 (0.37–0.40), G after B. So A / E / F are likely the Haram side, and B / G the far (hotel) side.
- **Before the prayers (adhan−45 … adhan)**, the cross-camera links are weak (≤ 0.2), apart from the A / E / F and B / G pairs. The inflow is spread out.
- **Over a 15-min window** (change of A / E / F in the last 5 min vs B's mean change over the next 15): corr 0.45–0.51, while B's own last 5 min gives 0.05.

## Camera mounts found in Street View (Nov 19; files 40–68)
| mount | where | heads | files |
|---|---|---|---|
| **Pole 1** | N side of the mosque near the NW corner (grass patch by the info sign and the minaret) | about 5–6: one dome head on top, a ring of 4–5 bullet heads pointing all ways | 03, 40–46 (2023 and 2024) |
| **Pole 2** | E / SE side of the mosque, near the Parking 2 entrance and the lattice ventilation wall; looking W at Manazil Al-Taqwa / Buraq hotels | a cluster of about 4–5 heads at mid-height, plus one higher | 60, 61 (May 2022); 69 (July 2024: the same pole with its cameras, **confirmed **, who checked it in Street View; the head count is clearer in the 2022 images) |
| **Pole 3** | S, in front of the curved facade of Taiba hotel, among the lamp posts | a cluster of about 3–4 heads | 66 (2024) |
| single cameras | under the roofs of the N kiosk row (Ghamama gifts, Rukn Al-Ghamama) | 1 each, small | 50–52 (2023 / 2024); may be the shops' own security cameras |
| single camera | on a lamp-post arm on Abu Ayyub Al-Ansari road (SE, towards the parking) | 1 | 67, 68 (2023; the images are rotated) |

**Points 8 and 9** (the Haram gate at the umbrellas; the SE road by the Millennium hotel, Feb 2026): no camera seen.

**Hypothesis:**
- 3 poles × about 4–5 heads ≈ the 13 cameras.
- Cameras on the same pole that look at the same open plaza move together at lag 0. The A/E/F cluster fits this.
- Cameras on different poles are separated by walking time. That fits the D (+4 min) and B/G (+5 min) lags after the salam.
- The A/E/F counts (212 / 134 / E ≈ A) suggest wide views of the open plaza.
- B/G (23 / 8) and H (15) suggest narrow paths. These could be Pole 3 (Taiba / hotel side, consistent with "hotel side, follows A by 5 min") or the single cameras.

Test it with the data, together with:
- each pole's sight lines;
- the walking distances between poles: Pole 1 to Pole 2 is about 60–80 m, Pole 1 to Pole 3 about 80–100 m (measure on image 01, scale bar 10 m).
