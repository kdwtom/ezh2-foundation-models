for CELL in PC-3 PC-9 keratinocyte GM23248 fibroblast_of_lung B_cell \
            endothelial_cell_of_umbilical_vein H1 HCT116 neural_cell \
            fibroblast_of_dermis hepatocyte mammary_epithelial_cell \
            OCI-LY1 DND-41 GM12878 A673 GM23338 skeletal_muscle_myoblast \
            SK-N-MC HepG2 neural_progenitor_cell HeLa-S3 K562 astrocyte myotube; do
    MOTIF="/home/dongwookim/homer/result/${CELL}/HOMER_Results/homerResults/motif1.motif"
    if [ -f "$MOTIF" ]; then
        echo "✅ $CELL"
    else
        echo "❌ $CELL"
    fi
done