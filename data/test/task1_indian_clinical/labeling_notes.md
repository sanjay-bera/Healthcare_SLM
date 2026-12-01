# Labelling Notes: Indian Clinical Abbreviation Test Set

## 1. Purpose

This dataset was created as an independent evaluation set for testing clinical abbreviation resolution in Indian healthcare contexts.

It evaluates whether a model can identify the correct full form of a medical abbreviation using its surrounding clinical context rather than relying only on the abbreviation itself.

## 2. Dataset Overview

| Property | Details |
|---|---|
| Total records | 100 |
| Unique abbreviation strings | 95 |
| Dataset type | Indian clinical abbreviation evaluation |
| Main task | Context-aware abbreviation expansion |
| Training overlap | Kept separate from MeDAL training data |

The dataset contains common clinical abbreviations, medication-frequency abbreviations, and context-dependent abbreviations.

## 3. Example Selection

The test set includes commonly encountered clinical abbreviations, including:

- Medication frequency: OD, BD, TDS, QID
- Medication instructions: HS, SOS, PRN
- Other clinical abbreviations: SOB, POD, C/O, PR

Repeated abbreviation strings were intentionally retained when different contexts represented different meanings. These examples test whether a model can use context to distinguish between possible expansions.

## 4. Labelling Structure

Each record contains the following information:

- `context`: The clinical sentence or surrounding text.
- `gold_expansion`: The intended full form of the abbreviation.
- `category`: The category assigned to the abbreviation.
- `source`: The recorded source or reference for the example.
- `ambiguity_note`: Additional information about context-dependent meanings.

## 5. Labelling Principles

The following principles were used when preparing the labels:

1. The expansion should match the clinical context.
2. The same abbreviation may have different expansions in different contexts.
3. Context-dependent meanings should not be treated as interchangeable.
4. Ambiguous examples should include an explanatory note rather than an unsupported assumption.
5. Medication-related abbreviations should be interpreted carefully because incorrect expansions may change clinical meaning.

Examples of context-dependent abbreviations include:

| Abbreviation | Possible meanings |
|---|---|
| OD | Once daily / Right eye |
| PR | Pulse rate / Per rectum |
| POD | Postoperative day / Other context-dependent meaning |
| SOB | Shortness of breath |
| C/O | Complains of / Care of |

## 6. Quality Checks

The dataset was checked for:

- Exactly 100 records.
- 95 unique abbreviation strings.
- Missing values and duplicate rows.
- Presence of required abbreviations: OD, BD, TDS, QID, HS, SOS and PRN.
- Availability of context, gold expansion and ambiguity information.

The recorded validation found zero missing or duplicate rows. Repeated abbreviation strings were retained where they represented distinct contexts.

## 7. Separation from Training Data

This Indian clinical test set was maintained separately from the MeDAL training and validation data.

It was used as an independent evaluation set to examine performance on Indian clinical abbreviation examples.

## 8. Limitations

- The dataset contains only 100 examples and cannot represent every clinical abbreviation used in India.
- Some abbreviations may vary across hospitals, specialties and regions.
- The labels have not undergone formal clinical validation by a qualified clinical panel.
- Results on this dataset should not be interpreted as evidence of clinical readiness.

This dataset is intended for experimental research evaluation only, not for clinical decision-making.
