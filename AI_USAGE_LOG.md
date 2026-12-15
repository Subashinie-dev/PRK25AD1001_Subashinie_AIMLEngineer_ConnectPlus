AI Usage Log



Task 01 – Data Understanding and EDA



Entry 1: Converting monthly\_fee into integers



Prompt used:



"I am a fresher using pandas. My column monthly\_fee has text values like '699', 'Rs 699' and '499'. Show me how to turn it into integers with .str methods and explain each step. Do not write the rest of my cleaning code."

Purpose: To understand how to remove currency text and convert the monthly fee column into integer values.

Verification: Tested the conversion using the customer dataset and checked the resulting values.



Entry 2: Handling missing avg\_speed\_mbps values



Question asked:



"Should I fill the missing avg\_speed\_mbps values with the column mean before I split the data?"



AI response: No. Filling missing values using the entire dataset before splitting can cause data leakage because information from test rows may influence the training process.



My decision: I decided not to fill missing avg\_speed\_mbps values during Task 01. Missing values will be handled inside the Task 02 model pipeline. The imputation method will be fitted using training data only.

Verification: Confirmed that the cleaned dataset retains 31 missing avg\_speed\_mbps values.

Task 2

Question asked : Is any of these columns data leakage for predicting customer churn next month?


AI response: Yes. final_bill_raised is a potential data leakage column when predicting customer churn next month.


My decision:

I will exclude final_bill_raised from the normal churn prediction model because it may contain information about the outcome. I will test its effect separately as required by the assessment.

 Task 3 – Stop Words Experiment

Experiment: Compared TF-IDF with and without `stop_words="english"`.

Observation: Without stop-word removal, the words "no" and "not" were retained. With English stop-word removal, both words were removed.

Decision: Kept the original TF-IDF configuration without stop-word removal because words such as "no internet" and "not working" carry important meaning in customer complaints.

Verification: Confirmed the vocabulary difference using Python.