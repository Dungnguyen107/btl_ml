import pandas as pd
from pathlib import Path as P

# 1. Cấu hình đường dẫn
base_dir = P(__file__).resolve().parent.parent
raw_path = base_dir / "data" / "raw" / "social_media_productivity_6000.csv"
output_path = base_dir /"data"/"processed"/ "cleaned_data.csv"

# 2. Đọc file và xử lí
df = pd.read_csv(raw_path)
df.fillna(df.median(numeric_only=True), inplace=True)
df['addiction_level'] = df['addiction_level'].fillna(df['addiction_level'].mode()[0])
mapping = {'Low': 0, 'Medium': 1, 'High': 2}
df['addiction_level'] = df['addiction_level'].map(mapping)

# 3. Lưu file
df.to_csv(output_path, index=False)
