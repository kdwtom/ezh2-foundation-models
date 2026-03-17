import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

TEST_CSV_PATH = "../data/processed/seq_512/test.csv"

# 1. 데이터 로드
df = pd.read_csv(TEST_CSV_PATH)

# 2. GC 비율 계산 함수
def calculate_gc_content(seq):
    seq = seq.upper()
    g_count = seq.count('G')
    c_count = seq.count('C')
    return (g_count + c_count) / len(seq) * 100

# 3. 데이터프레임에 적용
print("🧬 Calculating GC Content...")
df['GC_Content'] = df['sequence'].apply(calculate_gc_content)

# 4. 레이블 이름 매핑
df['Label_Name'] = df['label'].map({1: 'Positive (Peak)', 0: 'Negative (Non-Peak)'})

# 5. 분포 시각화 (KDE Plot)
plt.figure(figsize=(8, 6))
sns.kdeplot(data=df, x='GC_Content', hue='Label_Name', fill=True, 
            palette={'Positive (Peak)': '#e67e22', 'Negative (Non-Peak)': '#3498db'},
            alpha=0.5, linewidth=2)

plt.title("GC Content Distribution: Positive vs Negative", fontsize=16, fontweight='bold')
plt.xlabel("GC Content (%)", fontsize=14)
plt.ylabel("Density", fontsize=14)
plt.xlim(0, 100)
plt.tight_layout()
plt.savefig("gc_content_bias.png", dpi=300)
print("🎉 GC Content distribution plot saved as gc_content_bias_dnabert2.png")