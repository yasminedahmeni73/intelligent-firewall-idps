from src.ids.flow_converter import FlowConverter

converter = FlowConverter()

df = converter.convert(
    "dataset/captures/test_debug.csv"
)

print("Dimensions :", df.shape)
print("Nombre de features :", len(df.columns))
print("Features :", df.columns.tolist())

print("\nValeurs manquantes :")
print(df.isna().sum().sum())

assert df.shape[1] == 68

print("\nConversion réussie.")
