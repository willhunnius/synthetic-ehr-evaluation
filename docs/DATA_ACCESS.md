# Data Access Guide

This document provides step-by-step instructions for obtaining access to the eICU and MIMIC datasets required for this project.

---

## 🚀 Quick Start: MIMIC-IV Demo (No Credentialing Required!)

While waiting for full data access, use the **MIMIC-IV demo dataset**:

```bash
# Download and test with demo data
python scripts/download_demo_data.py

# Or use in Python
from src.data.mimic_demo_loader import MIMICDemoLoader
loader = MIMICDemoLoader()
df = loader.load()  # Auto-downloads if needed
```

**MIMIC-IV Demo**: https://physionet.org/content/mimic-iv-demo/2.2/
- ✅ **No credentialing required**
- ✅ 100 patients
- ✅ Perfect for testing code

---

## 📋 Overview

This project requires access to the **eICU Collaborative Research Database** through PhysioNet. The eICU dataset contains:
- **88,857 patient samples**
- **83 clinical features**
- **8.67% mortality rate**

---

## 🔐 PhysioNet Credentialing Process

### Step 1: Create PhysioNet Account

1. Go to [PhysioNet Registration](https://physionet.org/register/)
2. Create an account using your **university email** (.edu)
3. Verify your email address

### Step 2: Complete CITI Training

PhysioNet requires completion of the **CITI Program** training for human subjects research.

1. Go to [CITI Program](https://about.citiprogram.org/)
2. Create an account (affiliate with your university if possible)
3. Complete the following course:
   - **"Data or Specimens Only Research"** course
   - This typically takes 2-4 hours
4. Download your completion certificate/report

### Step 3: Submit Credentialing Application

1. Log into [PhysioNet](https://physionet.org/)
2. Go to **Settings** → **Credentialing**
3. Fill out the application:
   - **Training Course**: Select "CITI Data or Specimens Only Research"
   - **Training Date**: Date of completion
   - **Training Report**: Upload your CITI certificate
   - **Reference**: Provide supervisor/instructor contact
     - For CS598 DL4H: Use course instructor information
4. Submit application

**⏱️ Processing Time**: Typically 1-2 weeks

### Step 4: Register for CS598 PhysioNet Event

The course has a special event for expedited access:

1. Go to: https://physionet.org/events/mXyH7xM0Jyu6/
2. Register with your credentialed PhysioNet account
3. This may provide faster access for course-related work

---

## 📊 Dataset Access

### Option A: eICU Collaborative Research Database (Primary)

**URL**: https://physionet.org/content/eicu-crd/2.0/

After credentialing:
1. Go to the eICU dataset page
2. Click "Request Access"
3. Sign the Data Use Agreement (DUA)
4. Download access granted (usually immediate after DUA)

**Key Tables Needed**:
| Table | Description | Key Fields |
|-------|-------------|------------|
| `patient` | Patient demographics | age, gender, ethnicity, admissionweight |
| `apachePatientResult` | Severity scores | apachescore, actualhospitalmortality |
| `lab` | Laboratory values | All lab measurements |
| `vitalPeriodic` | Vital signs | heartrate, systemicsystolic, etc. |
| `diagnosis` | Diagnoses | ICD codes |

### Option B: MIMIC-IV Demo (Immediate Access - For Development)

**URL**: https://physionet.org/content/mimic-iv-demo/2.2/

This is a **de-identified demo dataset** that doesn't require credentialing:
- 100 patients
- Good for testing code before full data access
- Download immediately without application

```bash
# Download MIMIC-IV Demo
wget -r -N -c -np https://physionet.org/files/mimic-iv-demo/2.2/
```

### Option C: MIMIC-III (Alternative Full Dataset)

**URL**: https://physionet.org/content/mimiciii/1.4/

Similar credentialing process as eICU. Can be used if eICU access is delayed.

---

## 💾 Data Download Instructions

### Using wget (Recommended)

```bash
# Set credentials
export PHYSIONET_USER="your_username"
export PHYSIONET_PASS="your_password"

# Download eICU (after access granted)
wget -r -N -c -np --user $PHYSIONET_USER --password $PHYSIONET_PASS \
    https://physionet.org/files/eicu-crd/2.0/

# Move to project data folder
mv physionet.org/files/eicu-crd/2.0/* data/raw/eicu/
```

### Using Google Cloud (BigQuery)

eICU is also available on Google BigQuery:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a project (free tier available)
3. Access: `physionet-data.eicu_crd`
4. Query directly without downloading

```sql
-- Example: Get patient demographics
SELECT 
    patientunitstayid,
    age,
    gender,
    ethnicity,
    admissionweight,
    hospitaldischargestatus
FROM `physionet-data.eicu_crd.patient`
LIMIT 1000;
```

### Using PhysioNet's Cloud

PhysioNet offers cloud-based computing:
1. Go to dataset page
2. Click "Files" → "Cloud"
3. Launch Google Colab or similar
4. Data is pre-mounted

---

## 📁 Expected Data Structure

After downloading, organize data as follows:

```
data/
├── raw/
│   └── eicu/
│       ├── patient.csv.gz
│       ├── apachePatientResult.csv.gz
│       ├── lab.csv.gz
│       ├── vitalPeriodic.csv.gz
│       ├── diagnosis.csv.gz
│       └── ... (other tables)
├── processed/
│   ├── eicu_83_features.csv
│   ├── eicu_10_features.csv
│   └── feature_metadata.json
└── synthetic/
    └── (generated data will go here)
```

---

## ✅ Verification Checklist

Use this checklist to track your data access progress:

- [ ] PhysioNet account created
- [ ] CITI training completed
- [ ] CITI certificate uploaded
- [ ] Credentialing application submitted
- [ ] Credentialing approved (1-2 weeks wait)
- [ ] CS598 PhysioNet event registered
- [ ] eICU Data Use Agreement signed
- [ ] eICU data downloaded
- [ ] Data organized in `data/raw/eicu/`
- [ ] MIMIC-IV Demo downloaded (for development)

---

## ⚠️ Important Reminders

### Data Security (HIPAA Compliance)

1. **Never commit data to Git** - It's in `.gitignore`
2. **Never share data files** - Even de-identified data has restrictions
3. **Store locally only** - Don't upload to cloud storage without encryption
4. **Delete after project** - Follow data retention policies

### Data Use Agreement Terms

By using PhysioNet data, you agree to:
- Use data only for approved research
- Not attempt to identify patients
- Not share data with unauthorized parties
- Cite the data source in publications
- Report any data breaches immediately

---

## 🆘 Troubleshooting

### Credentialing Taking Too Long?

1. Email PhysioNet support: help@physionet.org
2. Mention CS598 DL4H course and deadline
3. Check if reference has responded to verification

### Can't Download Large Files?

Use Google Cloud/BigQuery approach instead of direct download.

### Need to Start Development Now?

Use MIMIC-IV Demo dataset (no credentialing required) to build and test your pipeline.

---

## 📚 References

- [PhysioNet Documentation](https://physionet.org/about/database/)
- [eICU Documentation](https://eicu-crd.mit.edu/)
- [CITI Training Guide](https://about.citiprogram.org/course/data-or-specimens-only-research/)

