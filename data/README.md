# Data dictionary for data/derived/sample_numeric_clean.csv (3000 rows; source: MulTaBench BIN_TEXT_KICKSTARTER_FUNDING)
row_id: integer. Position of the row in the raw parquet; links the sample to the raw file. No units.
goal: float. Funding target, in the project's own currency (see currency), not converted to any common currency.
country: string. 2-letter country code of the project (quotation marks removed in the clean file).
currency: string. Currency code in which goal is expressed (quotation marks removed in the clean file).
deadline: string, datetime "YYYY-MM-DD HH:MM:SS" (e.g. 2013-10-01 20:22:51). End of the funding campaign. No timezone marker in the file; timezone not stated (I am not sure; possibly UTC).
created_at: string, datetime "YYYY-MM-DD HH:MM:SS" (e.g. 2013-07-28 03:25:11). When the project was created. No timezone marker in the file; timezone not stated (I am not sure; possibly UTC).
disable_communication: boolean, values "True"/"False". Whether communication with the project creator was disabled.
Funding Status: string, outcome, "Successful" or "Failed".
name, desc: project title and short description (text, only in sample_text.csv; never read by the agent).
