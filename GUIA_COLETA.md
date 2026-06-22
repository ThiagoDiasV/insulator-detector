# Photo Collection Guide — to close out the ≥90% recall with stable precision

> ## 🎯 TARGET #1 (discovered in the map of the 12 defects, Jun/2026): **V-strings WITH a missing disc**
> The diagnosis proved that the ONLY data gap is **"V"-shaped strings with a defect**. We have ~4406
> **healthy** V-strings and only **~5 defective** ones → the model can't achieve precision AND recall at
> the same time (FT1 alarms on every V; ft3 alarms on no V). **Photograph V-strings with a missing disc,
> up close, from several angles.** Aim for **30-50** examples of defective V-strings. This, more than
> anything else, unlocks the model. (Both models already catch defects in VERTICAL strings.)



> **Why this guide exists.** With the current 44 photos (only **13 with a defect** → **12 crops of
> missing-disc**), the classifier *over-generalizes*: each retrain fixes one case and breaks
> another (augmentation → fine-tune #1 → fine-tune #2 all showed the same ceiling). The durable fix
> **is no longer model tuning — it's more real data**. This guide tells you exactly what to collect.

---

## 1. How much to collect (staged goals)

| Milestone | Photos WITH a defect (missing disc) | Varied HEALTHY strings | Expected result |
|---|---|---|---|
| **Today** | ~13 | ~17 | recall 85% / precision 85% (unstable) |
| **Milestone 1 — stabilize** | **+50** (total ~65) | **+50** | recall and precision stop "swapping errors" |
| **Milestone 2 — generalize** | **~150–200 unique frames** | ~150 | reliable performance outside this campaign |

> The dataset audit points to **>200 unique frames per defect type** as the point where the model
> truly generalizes. You don't need to get there all at once — **Milestone 1 (+50 with a defect)**
> should already stabilize what oscillates today.

## 2. How to frame the shot — **the most important factor**

- ✅ **The insulator string should fill at least ~20–30% of the frame's height.** Get close enough that
  the **individual discs are sharp**.
- ❌ **Avoid the wide panoramas** (tiny tower, <5% of the frame). Today **32% of the photos (14 of 44)
  are "undecidable"** precisely because of this — neither the human eye nor the model can judge them.
- 📐 Capture the **same defect from 2–3 angles/distances** (head-on and slightly oblique) — it helps the
  model recognize the fault from any flight position.

## 3. What to prioritize

1. **Missing disc** (glass insulator) — it's the defect of the supervised route, **priority #1**.
   Photograph strings with missing disc(s), up close.
2. **Healthy strings in variety** (V and I, various angles/lighting) — **this fixes the false
   alarms**. The DJI_0314/0318/0319 errors are healthy strings mistaken for a defect; the model
   needs to see many healthy ones in those framings.
3. **Secondary** (when possible): rust (suspensions, yoke, vari-grip), bird's nest (vari-grip).

## 4. Vary the conditions

The current 44 are **all from a sunny day, the same campaign**. So the model doesn't get "addicted" to
that condition, also collect: **overcast sky, early morning / late afternoon**, and ideally
**different towers/lines**.

## 5. Set aside a TEST set (honest metrics)

Set aside **~30–50 photos (defect + healthy) that will NEVER enter training** — only for measuring.
Today we measure on the same 44 that generate the training crops, which makes the numbers
**optimistic**. A held-out set gives the real production number.

## 6. The workflow (the tool already exists)

1. **Collect** the photos following items 2–4.
2. **Drop the folder** into the **Analysis** tab of the app (it processes them all).
3. **Review** in the **Review of real photos** tab (you mark the ground truth — takes minutes).
4. **Let me know** — I extract the crops, retrain, and run the **double-val** (val on the base + the
   real photos) before promoting. The validated base is **never** put at risk.

---

### One-line summary
**Collect ~50 close-up photos WITH a missing disc + ~50 varied healthy strings (and set aside ~40 just
for testing).** That stabilizes what oscillates today — and it's the only honest path to the ≥90%.
