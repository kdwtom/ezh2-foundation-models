import os
import pandas as pd
import subprocess

# ==========================================
# 1. 경로 및 타겟 모티프 설정
# ==========================================
# 사용자님의 실제 경로에 맞게 매핑
DATA_ROOT = "/home/dongwookim/final_SBC/data"
HOMER_ROOT = "/home/dongwookim/homer/result"

# 각 세포주별로 핀셋 치환할 최우선 타겟 모티프 키워드
TARGET_MOTIFS = {
    "K562": "GATA",           # GATA 패밀리 (적혈구 마스터)
    "GM12878": "RUNX",        # RUNX 패밀리 (혈액/면역 마스터)
    "HCT116": "FOXA1",        # FOXA1 (개척자 전사인자)
    "PC-3": "NFATC2",         # NFATC2 (전이 촉진)
    "PC-9": "AR-halfsite",    # AR/NR (약물 내성 및 생존)
    "HepG2": "CTCF",          # CTCF (3D 게놈 루프)
    "H1": "Homeobox",         # 발생 유전자 봉인
    "A673": "Homeobox",       # 발생 유전자 봉인
    "GM23248": "Homeobox"     # 발생 유전자 봉인
}

def main():
    for cell, keyword in TARGET_MOTIFS.items():
        print(f"\n🚀 Processing {cell}... (Target: {keyword})")
        
        # 파일 경로 설정
        tsv_path = os.path.join(DATA_ROOT, cell, "New_EZH2_Candidates_GeneCentric.tsv")
        homer_results_txt = os.path.join(HOMER_ROOT, cell, "HOMER_Results", "knownResults.txt")
        homer_known_dir = os.path.join(HOMER_ROOT, cell, "HOMER_Results", "knownResults")
        
        if not os.path.exists(tsv_path) or not os.path.exists(homer_results_txt):
            print(f"⚠️ Missing files for {cell}. Skipping.")
            continue

        # ==========================================
        # 2. 임시 표준 BED 파일 생성 (TSV -> BED)
        # ==========================================
        df = pd.read_csv(tsv_path, sep='\t')
        temp_bed_path = os.path.join(DATA_ROOT, cell, f"temp_{cell}.bed")
        
        bed_df = pd.DataFrame({
            'chrom': df['chrom'],
            'start': df['start'],
            'end': df['end'],
            'name': df['peak_id'],
            'score': '.',
            'strand': '+'
        })
        bed_df.to_csv(temp_bed_path, sep='\t', header=False, index=False)

        # ==========================================
        # 3. 타겟 모티프 파일(knownX.motif) 자동 탐색
        # ==========================================
        # HOMER 결과 파일을 읽어서 키워드가 포함된 가장 상위 모티프를 찾음
        try:
            results_df = pd.read_csv(homer_results_txt, sep='\t')
        except Exception as e:
            print(f"⚠️ Error reading HOMER results for {cell}: {e}")
            continue
            
        motif_file_name = None
        # 데이터프레임의 index는 0부터 시작하므로, 실제 랭킹은 index + 1 입니다.
        for index, row in results_df.iterrows():
            motif_name = str(row.iloc[0]) # 첫 번째 열: Motif Name
            
            if keyword.lower() in motif_name.lower():
                # n번째 줄에 있으면 파일명은 known{n}.motif 가 됩니다.
                motif_file_name = f"known{index + 1}.motif" 
                
                short_name = motif_name.split('/')[0] if '/' in motif_name else motif_name
                print(f"   ✅ Found matching motif: {short_name} -> {motif_file_name}")
                break
                
        if not motif_file_name:
            print(f"   ❌ Could not find motif containing '{keyword}' in top results.")
            continue

        motif_full_path = os.path.join(homer_known_dir, motif_file_name)

        # ==========================================
        # 4. HOMER annotatePeaks.pl 실행 (좌표 추출)
        # ==========================================
        output_mbed = os.path.join(DATA_ROOT, cell, f"{cell}_{keyword}_Target_Coordinates.bed")
        
        # 실행할 커맨드 구성
        cmd = [
            "annotatePeaks.pl", temp_bed_path, "hg38",
            "-m", motif_full_path,
            "-mbed", output_mbed
        ]
        
        print(f"   🔍 Extracting exact {keyword} coordinates...")
        # subprocess로 HOMER 실행 (출력은 무시)
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # 임시 파일 삭제
        os.remove(temp_bed_path)
        
        if os.path.exists(output_mbed):
            print(f"   🎉 Success! Saved 10bp coordinates to: {output_mbed}")
        else:
            print(f"   ❌ Failed to create coordinates file.")

if __name__ == "__main__":
    main()