# QA Validation Checklist — BAOS AI

Use this checklist to validate the application after deployment or changes.

---

## 1. UI Rendering Checks

### Layout & Structure
- [ ] App loads without errors: `streamlit run streamlit_app.py`
- [ ] Hero header renders with gradient background and badge
- [ ] Sidebar shows dark theme with readable light text
- [ ] Port selector dropdown works and lists available ports
- [ ] Navigation radio buttons switch between pages
- [ ] Training status indicator shows correct state (green/amber)

### Color & Contrast
- [ ] Main area has light neutral background (`#f4f6f9`)
- [ ] All text in main area is dark gray, NOT pure black
- [ ] Sidebar text is light on dark background
- [ ] Form labels are clearly visible (dark text)
- [ ] Form inputs have white background with dark text
- [ ] No dark-on-dark text anywhere in the application

### Responsiveness
- [ ] Browser resize does not cause horizontal scrollbar
- [ ] Columns stack properly on narrow viewports
- [ ] KPI cards wrap to 2 columns on small screens
- [ ] Recommendation cards remain readable at all widths

### Components
- [ ] KPI cards render with equal height and aligned spacing
- [ ] Section headers display with consistent typography
- [ ] Expanders open/close without layout shift
- [ ] Model performance cards are readable with proper spacing

---

## 2. Recommendation Flow Checks

### Input Form
- [ ] All 9 input fields render in 3-column layout
- [ ] Vessel Name accepts text input
- [ ] Vessel Type dropdown shows correct options from port config
- [ ] LOA, Draft, DWT number inputs accept valid ranges
- [ ] ETA Date and Time pickers work correctly
- [ ] Submit button has primary styling (blue gradient)

### AI Recommendation
- [ ] Click "Get Berthing Recommendation" triggers spinner
- [ ] Success banner appears with correct vessel info
- [ ] KPI row shows 4 metrics (Confidence, Wait, Service, Options)
- [ ] 3 recommendation cards render side by side
- [ ] Each card shows: rank badge, berth code, metrics, pros/cons, explanation
- [ ] Cards have hover effect (lift + shadow)
- [ ] Gantt schedule panel shows timeline with wait + service bars
- [ ] AI Reasoning expander contains insight cards for each recommendation
- [ ] Detailed Comparison Table expander shows data table

### Edge Cases
- [ ] Empty vessel name still produces recommendations
- [ ] Very large LOA (>300m) shows fewer berth options or "No berths" error
- [ ] Very deep draft (>15m) limits available berths
- [ ] Non-trained port shows warning message and stops

---

## 3. Admin & Training Checks

### Data Ingestion Tab
- [ ] Port name input defaults to selected port
- [ ] File uploader accepts .xlsx and .xls files
- [ ] "Ingest Uploaded Data" button is disabled when no file selected
- [ ] "Load Chennai Sample" button loads sample data
- [ ] Success banner shows record count and berth count
- [ ] Available Ports section lists ingested ports with status badges

### Model Training Tab
- [ ] Port selector shows only ingested ports
- [ ] "Train Models" button triggers spinner with descriptive text
- [ ] Training completion shows success banner with timing info
- [ ] Balloons animation plays on success
- [ ] Training Summary shows KPI cards (samples, features, time)

### Model Performance Tab
- [ ] Port selector shows only trained ports
- [ ] 3 model cards render side by side
- [ ] Service Time card shows Train/Test MAE and R²
- [ ] Berth Suitability card shows CV/Test Accuracy
- [ ] Delay Predictor card shows Train/Test MAE and R²
- [ ] "No trained models" message shows when no ports trained

---

## 4. Optimization Correctness

### Model Quality
- [ ] Service Time R² > 0 (model learns something)
- [ ] Berth Suitability accuracy > 10% (better than random)
- [ ] Delay Predictor R² > 0
- [ ] Test metrics are close to training metrics (no severe overfitting)

### Recommendation Quality
- [ ] Rank #1 has highest confidence score
- [ ] Wait time predictions are positive (>0 hours)
- [ ] Service time predictions are reasonable (4-200 hours)
- [ ] Confidence scores are between 0-100%
- [ ] Risk scores are between 0-100%
- [ ] At least 1 pro and 1 con generated per recommendation

### Hard Constraints
- [ ] Vessels with LOA > berth max_loa are excluded
- [ ] Vessels with Draft > berth max_draft are excluded
- [ ] At least 1 berth remains eligible for standard vessels

---

## 5. KPI Validation

### Top KPI Values
- [ ] Confidence: displayed as percentage, colored by threshold
- [ ] Wait Time: displayed in hours with 1 decimal
- [ ] Service Time: displayed in hours, integer format
- [ ] Options Count: matches number of recommendation cards

### Model Metrics Display
- [ ] MAE values displayed with 2 decimal places + "h" suffix
- [ ] R² values displayed with 3 decimal places
- [ ] Accuracy values displayed as percentage

---

## 6. Explanation Verification

### Pros/Cons Generation
- [ ] "High historical suitability" appears for berths with >50% suitability
- [ ] "Short expected wait" appears when wait < 2 hours
- [ ] "Comfortable LOA fit" appears when LOA/berth ratio < 0.7
- [ ] "Good under-keel clearance" appears when clearance > 3m
- [ ] "Long expected wait" appears when wait > 6 hours
- [ ] "Tight clearance" appears when clearance < 1m

### Explanation Narrative
- [ ] Each card footer has readable explanation text
- [ ] Explanation includes confidence percentage
- [ ] Explanation includes wait time estimate
- [ ] Explanations are unique per berth option (not duplicated)

---

## 7. Test Data Validation

### Dataset Files
- [ ] `test_data/dataset_1_normal_ops.xlsx` exists with ~200 records
- [ ] `test_data/dataset_2_congestion.xlsx` exists with ~300 records
- [ ] `test_data/dataset_3_large_draft.xlsx` exists with ~150 records
- [ ] `test_data/dataset_4_equipment_constraint.xlsx` exists with ~180 records
- [ ] `test_data/dataset_5_mixed_priority.xlsx` exists with ~250 records
- [ ] All datasets have required columns: PortCode, BerthCode, VesselType, LOA, ADraught, EOSP, POB, ALL FAST, LAST LINE, COSP

### Dataset Ingestion
- [ ] Each dataset can be uploaded via Admin UI
- [ ] Each dataset produces successful ingestion
- [ ] Models can be trained on each dataset
- [ ] Recommendations work after training on each dataset
