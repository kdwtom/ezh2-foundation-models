#!/bin/bash
# extract_homerResult_motif_v2.sh

HOMER_ENV="/home/dongwookim/miniconda3/envs/alphagenome"
ANNOTATEPEAK="${HOMER_ENV}/share/homer/bin/annotatePeaks.pl"

declare -A ENCFF_MAP
ENCFF_MAP["PC-3"]="ENCFF080GLG"
ENCFF_MAP["PC-9"]="ENCFF273QYB"
ENCFF_MAP["keratinocyte"]="ENCFF912WHK"
ENCFF_MAP["GM23248"]="ENCFF940MZW"
ENCFF_MAP["fibroblast_of_lung"]="ENCFF071HYM"
ENCFF_MAP["B_cell"]="ENCFF890KQX"
ENCFF_MAP["endothelial_cell_of_umbilical_vein"]="ENCFF008JHM"
ENCFF_MAP["H1"]="ENCFF798ICZ"
ENCFF_MAP["HCT116"]="ENCFF809YPD"
ENCFF_MAP["neural_cell"]="ENCFF148JJS"
ENCFF_MAP["fibroblast_of_dermis"]="ENCFF101SNJ"
ENCFF_MAP["hepatocyte"]="ENCFF444WFP"
ENCFF_MAP["mammary_epithelial_cell"]="ENCFF199BEY"
ENCFF_MAP["OCI-LY1"]="ENCFF191SRY"
ENCFF_MAP["DND-41"]="ENCFF166GJS"
ENCFF_MAP["GM12878"]="ENCFF604QBE"
ENCFF_MAP["A673"]="ENCFF974ZQX"
ENCFF_MAP["GM23338"]="ENCFF134QBM"
ENCFF_MAP["skeletal_muscle_myoblast"]="ENCFF416TDZ"
ENCFF_MAP["SK-N-MC"]="ENCFF117AMM"
ENCFF_MAP["HepG2"]="ENCFF109JCT"
ENCFF_MAP["neural_progenitor_cell"]="ENCFF844JEK"
ENCFF_MAP["HeLa-S3"]="ENCFF568QUD"
ENCFF_MAP["K562"]="ENCFF748NKP"
ENCFF_MAP["astrocyte"]="ENCFF832XAW"
ENCFF_MAP["myotube"]="ENCFF050BBP"

EZH2_ROOT="/home/dongwookim/COGS181/data/EZH2_original"
HOMER_ROOT="/home/dongwookim/homer/result"
DATA_ROOT="/home/dongwookim/final_SBC/data"
MOTIF_RANK=1

for CELL in "${!ENCFF_MAP[@]}"; do
    ENCFF="${ENCFF_MAP[$CELL]}"
    MOTIF_FILE="${HOMER_ROOT}/${CELL}/HOMER_Results/homerResults/motif${MOTIF_RANK}.motif"
    PEAK_BED_GZ="${EZH2_ROOT}/${ENCFF}.bed.gz"
    OUT_BED="${DATA_ROOT}/${CELL}/${CELL}_homerMotif${MOTIF_RANK}_Target_Coordinates.bed"

    echo "=========================================="
    echo "Cell: $CELL (${ENCFF})"

    if [ ! -f "$MOTIF_FILE" ]; then
        echo "[SKIP] motif 파일 없음: $MOTIF_FILE"
        continue
    fi

    if [ ! -f "$PEAK_BED_GZ" ]; then
        echo "[SKIP] Peak BED 없음: $PEAK_BED_GZ"
        continue
    fi

    mkdir -p "$(dirname "$OUT_BED")"

    # ==========================================
    # 핵심 수정: 4번째 컬럼을 고유 peak ID로 교체
    # 원본: . (점) → peak_1, peak_2, ... 로 변환
    # ==========================================
    PEAK_BED=$(mktemp /tmp/${CELL}_EZH2_XXXXXX.bed)
    zcat "$PEAK_BED_GZ" | awk 'BEGIN{i=1} {
        print $1"\t"$2"\t"$3"\t""peak_"i"\t"$5"\t""+"
        i++
    }' > "$PEAK_BED"

    echo "   Peaks: $(wc -l < $PEAK_BED)"

    perl "$ANNOTATEPEAK" \
        "$PEAK_BED" \
        hg38 \
        -m "$MOTIF_FILE" \
        -mbed "$OUT_BED" \
        > /dev/null 2>&1

    rm -f "$PEAK_BED"

    if [ -f "$OUT_BED" ] && [ -s "$OUT_BED" ]; then
        # 헤더 제외한 실제 모티프 수
        N_MOTIFS=$(grep -v "^track" "$OUT_BED" | wc -l)
        echo "[OK] Saved: $OUT_BED ($N_MOTIFS motifs)"
    else
        echo "[FAIL] 생성 실패: $OUT_BED"
    fi
done

echo ""
echo "Done!"