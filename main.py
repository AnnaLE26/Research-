import pandas as pd

# Schema Dictionary
schema = {
    "A1": {
        "label": "Country",
        "type": "single",
        "responses": {
            1: "Germany",
            2: "Poland",
            3: "Italy",
            4: "France"
        }
    },
    "A2": {
        "label": "Age",
        "type": "single",
        "responses": {
            1: "16-17",
            2: "18-24",
            3: "25-34",
            4: "35-44",
            5: "45-54",
            6: "55-64",
            7: "65+",
            8: "Don't know",
            9: "Prefer not to say"
        },
        "categories": {
            "18-34": [1, 2],
            "35-54": [3, 4],
            "55+": [5, 6]
        }
    },
    "A3": {
        "label": "Gender",
        "type": "single",
        "responses": {
            1: "Male",
            2: "Female",
            3: "Other",
            4: "Don't know",
            5: "Prefer not to say"
        }
    },
    "A4": {
        "label": "Education",
        "type": "single",
        "responses": {
            1: "Below degree",
            2: "Degree or above"
        }
    },
    "Q1": {
        "label": "Biotech Familiarity",
        "type": "single",
        "scale": "direct",
        "responses": {
            1: "Not at all familiar",
            2: "Slightly familiar",
            3: "Moderately familiar",
            4: "Very familiar",
            5: "Extremely familiar"
        }
    },
    "Q2": {
        "label": "Trust & Acceptance",
        "type": "single",
        "scale": "direct",
        "responses": {
            1: "Very uncomfortable",
            2: "Somewhat uncomfortable",
            3: "Neither comfortable nor uncomfortable",
            4: "Somewhat comfortable",
            5: "Very comfortable"
        }
    },
    "Q4": {
        "label": "Attitude toward Biotech",
        "type": "single",
        "scale": "direct",
        "responses": {
            1: "Strongly against",
            2: "Somewhat against",
            3: "Neither in favor nor against",
            4: "Somewhat in favor",
            5: "Strongly in favor"
        }
    },
    "Q5": {
        "label": "NGT vs GMO Awareness",
        "type": "single",
        "responses": {
            1: "Heard of both, understood difference",
            2: "Heard of both, did not understand difference",
            3: "Heard of GMOs only",
            4: "Heard of neither"
        }
    },
    "Q6": {
        "label": "FOP Labelling",
        "type": "single",
        "responses": {
            1: "Keep GMO-free labels as is",
            2: "Update labels to reflect EU rules"
        }
    },
    "Q7": {
        "label": "UPF Awareness",
        "type": "single",
        "scale": "direct",
        "responses": {
            1: "Not at all familiar",
            2: "Slightly familiar",
            3: "Moderately familiar",
            4: "Very familiar",
            5: "Extremely familiar"
        }
    },
    "Q8": {
        "label": "UPF Risk Perception",
        "type": "single",
        "scale": "direct",
        "responses": {
            1: "Not at all concerned",
            2: "Slightly concerned",
            3: "Moderately concerned",
            4: "Very concerned",
            5: "Extremely concerned"
        }
    },
    "Q9": {
        "label": "Nutri-Score",
        "type": "single",
        "responses": {
            1: "Mandatory in current form",
            2: "Mandatory but improved",
            3: "Voluntary",
            4: "Opposed"
        }
    },
    "Q10": {
        "label": "Sugar Taxes",
        "type": "single",
        "scale": "direct",
        "responses": {
            1: "Strongly against",
            2: "Somewhat against",
            3: "Neither in favor nor against",
            4: "Somewhat in favor",
            5: "Strongly in favor"
        }
    },
    "Q11": {
        "label": "UPF Warning Labels",
        "type": "single",
        "responses": {
            1: "Would significantly reduce purchase likelihood",
            2: "Would somewhat reduce purchase likelihood",
            3: "Would not affect - already informed",
            4: "Would not affect - no significant risk",
            5: "Would consider labels excessive"
        }
    }
}

df = pd.read_csv("data.csv")
df = df.reset_index(drop=True)

print("Erste 5 Zeilen:")
print(df.head())

print ("Anzahl Zeilen und Spalten:")
print(df.shape)

print("Spaltennamen:")
print(df.columns)

print("Datentypen:")
print(df.dtypes)

print ("Spalte Q1:")
print(df["Q1"])

print("Wie oft kommt jeder Wert vor:")
print(df["Q1"].value_counts())

print("Fehlende Werte pro Spalte:")
print(df.isnull().sum())

#leere Spalte löschen
df = df.drop(columns=["Q5.O5.text_entry"])

print("Spalte gelöscht - neue Anzahl Spalten:")
print(df.shape)

print("Verteilung Land (A1):")
print(df["A1"].value_counts())

print("Verteilung Alter (A2):")
print(df["A2"].value_counts())

print("Verteilung Geschlecht (A3):")
print(df["A3"].value_counts())

print ("Verteilung Abschluss (A4):")
print(df["A4"].value_counts())

print("Verteilung Gehalt (A5):")
print(df["A5"].value_counts())

#Ungültige Antowrten bei Alter entfernen
df = df[df["A2"] != 8]
df = df[df["A2"] != 9]

#Ungültige Antoworten bei Geschlecht entfernen 
df = df[df["A3"] != 4]

#Ungültige Antwort bei Gehalt entfernen
df = df [df["A5"] != 10]
df = df[df["A5"] != 11]

print("Neue Anzahl Zeilen nach Bereinigung:")
print(df.shape)

#Exclude Don't know und Prefer not to say 
# For Q1, Q2, Q3, Q4, Q6, Q7, Q8, Q9, Q10, Q11 these are the values 7 and 7 
questions = ["Q1", "Q2", "Q4", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]

for question in questions: 
    df = df[df[question] != 6]
    df = df[df[question] != 7]

# For Q3, Dont know = 9 and Prefer not to say = 10
df = df[df["Q3.O9"] != 1]
df = df[df["Q3.O10"] != 1]

print("New number of rows after exlusion:")
print(df.shape)

#Save to clean dataset
df.to_csv("clean_data.csv", index=False)
print("Cleaned dataset saved as clean_data.csv")

# Calculate MOE
import math
#Sample size
n = len(df)
print("Sample size:")
print(n)
#Confidence level 95% -> z-score = 1.96
z = 1.96
p = 0.5
moe = z * math.sqrt((p * (1 - p)) / n)
moe_percentage = round(moe * 100, 2)

print("Margin of Error (95% confidence level):")
print(str(moe_percentage) + "%")

#Distribution of sample
print("Distributin Country (A1):")
print(df["A1"].value_counts())
print(df["A1"].value_counts(normalize=True).mul(100).round(1))

print("Distribution Age (A2):")
print(df["A2"].value_counts())
print(df["A2"].value_counts(normalize=True).mul(100).round(1))

print("Distribution Gender (A3):")
print(df["A3"].value_counts())
print(df["A3"].value_counts(normalize=True).mul(100).round(1))

print("Distribution Education (A4):")
print(df["A4"].value_counts())
print(df["A4"].value_counts(normalize=True).mul(100).round(1))

print("Distribution Income (A5):")
print(df["A5"].value_counts())
print(df["A5"].value_counts(normalize=True).mul(100).round(1))

from scipy import stats
#Test normal distribution for all main questions
questions = ["Q1", "Q2", "Q4", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]

print("Shapiro-Wilk Test for normal distribution:")
for question in questions:
    stat, p = stats.shapiro(df[question])
    if p > 0.05:
        result = "normally distributed"
    else:
        result = "not normally distributed"
    print(question + ": p=" + str(round(p,4)) + " -> " + result)
#Response Rate
total_raw = 2042 #original sample 
total_clean = len(df) 
response_rate = round((total_clean / total_raw) * 100, 2)
print("Response Rate: str(response_rate) + "%")
#Missing value rate
print ("Missing value per question (after cleaning):")
print(df[["Q1", "Q2", "Q4", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]])
#Standard deviation per question 
print("Standard deviation per question:")
questions = ["Q1", "Q2", "Q4", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]
for question in questions:
    sd = round(df[question].std(), 2)
    mean = round(df[question].mean(), 2)
    print(question + ": Mean=" str(mean) + ", SD=" + str(sd))
# Frequency Table
questions = ["Q1", "Q2", "Q4", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]

print("Frequency Tables.")
for question in questions: 
    print("n/" + question + ":")
    freq = df[question].value_counts().sort_index()
    perc = df[question].value_counts(normalize=True).mul(100).round(1).sort_index()
    freq_table = pd.DataFrame({"Frequency": freq, "Percent": perc})
    print(freq_table)

print(df["A1"].value_counts().sort_index())

#Rename country labels
df["A1"] = df["A1"].map({1: "Germany", 2: "Poland", 3: "Italy", 4: "France"})
              
#Rename age labels
df["A2"] = df["A2"].map({1: "18-24", 2: "25-34", 3: "35-44", 4: "45-54", 5: "55-64", 6: "65+"})

#Rename gender

df["A3"] = df["A3"].map({1: "Male", 2: "Female", 3: "Other"})

#Rename education labels
df["A4"] = df["A4"].map({1: "Below degree", 2: "Degree above"})

# Crosstabs
print("\nCrosstab Q1 x Country (A1): ")
ct_q1_country = pd.crosstab(df["A1"], df["Q1"], normalize="index").mul(100).round(1)
print(ct_q1_country)

print("\nCrosstab Q1 x Age (A2):")
ct_q1_age = pd.crosstab(df["A2"], df["Q1"], normalize="index").mul(100).round(1)
print(ct_q1_age)

print("\nCrosstab Q1 x Gender (A3):")
ct_q1_gender = pd.crosstab(df["A3"], df["Q1"], normalize="index").mul(100).round(1)
print(ct_q1_gender)

print("\nCrosstab Q1 x Education (A4):")
ct_q1_education = pd.crosstab(df["A4"], df["Q1"], normalize="index").mul(100).round(1)
print(ct_q1_education)

#Crosstabs Q2
print("\nCrosstab Q2 x Country (A1): ")
ct_q2_country = pd.crosstab(df["A1"], df["Q2"], normalize="index").mul(100).round(1)
print(ct_q2_country)

print("\nCrosstab Q2 x Age (A2):")
ct_q2_age = pd.crosstab(df["A2"], df["Q2"], normalize="index").mul(100).round(1)
print(ct_q2_age)

print("\nCrosstab Q2 x Education (A4):")
ct_q2_education = pd.crosstab(df["A4"], df["Q2"], normalize="index").mul(100).round(1)
print(ct_q2_education)

print("\nCrosstab Q2 x Gender (A3):")
ct_q2_gender = pd.crosstab(df["A3"], df["Q2"], normalize="index").mul(100).round(1)
print(ct_q2_gender)

#Crosstabs Q4 
print("\nCrosstab Q4 x Country (A1):")
ct_q4_country = pd.crosstab(df["A1"], df["Q4"], normalize="index").mul(100).round(1)
print(ct_q4_country)

print("\nCrosstab Q4 x Age (A2):")
ct_q4_age = pd.crosstab(df["A2"], df["Q4"], normalize="index").mul(100).round(1)
print(ct_q4_age)

print("\nCrosstab Q4 x Education (A4):")
ct_q4_education = pd.crosstab(df["A4"], df["Q4"], normalize="index").mul(100).round(1)
print(ct_q4_education)

print("\nCrosstab Q4 x Gender (A3):")
ct_q4_gender = pd.crosstab(df["A3"], df["Q4"], normalize="index").mul(100).round(1)
print(ct_q4_gender)