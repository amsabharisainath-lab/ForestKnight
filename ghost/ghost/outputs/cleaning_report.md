# Ghost Population — Step 1 Cleaning Report

## sites
- **rows_after:** `120`
- **duplicates_removed:** `0`

## species
- **rows_after:** `10`
- **duplicates_removed:** `0`

## habitat_by_wave
- **rows_before:** `492`
- **rows_after:** `480`
- **duplicates_removed:** `12`
- **out_of_0_1_set_missing:** `16`
- **missing_cells:** `59`

## surveys
- **rows_before:** `5864`
- **rows_after:** `5760`
- **duplicates_removed:** `104`
- **negative_minutes_set_missing:** `19`
- **indices_outside_0_1_set_missing:** `111`
- **active_gt_scheduled_flagged_and_capped:** `15`
- **zero_active_minutes_no_evidence:** `443`
- **missing_active_minutes_no_evidence:** `76`

## detector_outputs
- **rows_before:** `58637`
- **rows_after:** `57600`
- **duplicates_removed:** `1037`
- **true_false_mapped_to_1_0:** `213`
- **invalid_detection_set_missing:** `0`
- **percent_scores_converted_to_decimal:** `263`
- **scores_outside_0_1_set_missing:** `200`
- **negative_event_counts_set_missing:** `138`
- **missing_reported_detection_kept_nan:** `4702`

## reference_occupancy
- **rows_after:** `2400`
- **duplicates_removed:** `0`
- **cal_sites_count:** `60`
- **blind_sites_count:** `60`

## Handling Rules
- Missing reported_detection values remain NaN (never imputed as 0).
- Surveys with active_minutes == 0 or NaN have has_evidence = 0 (zero active minutes gives no evidence).
- Surveys with active_minutes > scheduled_minutes are flagged (active_gt_scheduled_flag=1) and effective_active_minutes is capped at scheduled_minutes.