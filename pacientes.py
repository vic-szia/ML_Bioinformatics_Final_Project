import pandas as pd
from matplotlib import pyplot as plt

"""
columnas = pd.read_csv("Pan-cancer_mRNA.csv").columns[1:]
centro = pd.read_csv("centro.csv")
muestras = pd.read_csv("labels.csv")

df = pd.DataFrame([c.split("-")[1:] for c in columnas], columns=["Centro", "Paciente", "Muestra"])
df["Muestra"] = df["Muestra"].apply(int)
df = df.join(centro.set_index("TSS Code"), on="Centro", how="left")
df = df.join(muestras.set_index("Code"), on="Muestra", how="left")
df.rename(columns={"Paciente": "Patient"}, inplace=True)
df.set_index("Patient", inplace=True)
df.rename(columns={"Centro": "CenterCode", "Muestra": "SampleCode", "Study Name": "CancerType", "Definition": "SampleType"}, inplace=True)
df.drop(columns=["BCR", "Short Letter Code"], inplace=True)
print(df.groupby(["SampleType", "CancerType"]).size())
df = df.loc[df["SampleCode"] == 1] 
df.drop(columns=["SampleCode", "SampleType"], inplace=True)
df.to_csv("columnas_procesadas.csv", index=True)
"""
df = pd.read_csv("columnas_procesadas.csv", index_col=0)

adenocarcirmas = [
    "Lung adenocarcinoma",
    "Colon adenocarcinoma",
    "Rectum adenocarcinoma",
    "Prostate adenocarcinoma",
    "Stomach adenocarcinoma",
    "Breast invasive carcinoma",
    "Uterine Corpus Endometrial Carcinoma"
]
unir_colon_recto = lambda x: "Colorectal adenocarcinoma" if x in ["Colon adenocarcinoma", "Rectum adenocarcinoma"] else x
df["CancerType"] = df["CancerType"].apply(unir_colon_recto)
df_adenocarcinoma = df[df["CancerType"].isin(adenocarcirmas)].copy()
print(df_adenocarcinoma.head())
df_adenocarcinoma["Organ"] = (
    df_adenocarcinoma["CancerType"]
    .astype(str)
    .str.split()
    .str[0]
)
df_adenocarcinoma.to_csv("adenocarcinomas.csv", index=True)
