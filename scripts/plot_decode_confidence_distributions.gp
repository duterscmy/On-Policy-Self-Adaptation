if (!exists("bins")) bins = "confidence_bins.csv"
if (!exists("outdir")) outdir = "."

set datafile separator comma
set encoding utf8
set border 3 linewidth 1.2
set tics nomirror out
set grid ytics lc rgb "#D9D9D9" lw 1
set xlabel "Sampled-token confidence  p(y_t | y_{<t}, x)"
set xtics rotate by 0 center
set key opaque noenhanced samplen 1.5 spacing 1.15

# Rows are six consecutive 10-bin blocks: Base, Vanilla, Geometry, Bernoulli,
# SuRe, and update-matched PowerOPD.
set terminal pngcairo size 2400,1450 enhanced font "Liberation Serif,22"
set output outdir . "/confidence_token_share.png"
set title "Distribution of generated-token confidence"
set ylabel "Share of generated tokens (%)"
set yrange [0:*]
plot bins every ::1::10 using 0:5:xticlabels(3) with linespoints lw 4 pt 7 ps 1.1 lc rgb "#777777" title "Base", \
     bins every ::11::20 using ($0-10):5 with linespoints lw 4 pt 5 ps 1.1 lc rgb "#4C78A8" title "Vanilla OPD", \
     bins every ::21::30 using ($0-20):5 with linespoints lw 4 pt 9 ps 1.1 lc rgb "#54A24B" title "Geometry-corrected OPD", \
     bins every ::31::40 using ($0-30):5 with linespoints lw 4 pt 11 ps 1.1 lc rgb "#F58518" title "Bernoulli OPD", \
     bins every ::41::50 using ($0-40):5 with linespoints lw 4 pt 13 ps 1.1 lc rgb "#E45756" title "SuRe", \
     bins every ::51::60 using ($0-50):5 with linespoints lw 4 pt 3 ps 1.1 lc rgb "#7A5195" title "PowerOPD (matched)"

set output outdir . "/confidence_mean_token_count.png"
set title "Generated-token count by confidence"
set ylabel "Mean tokens per response"
plot bins every ::1::10 using 0:6:xticlabels(3) with linespoints lw 4 pt 7 ps 1.1 lc rgb "#777777" title "Base", \
     bins every ::11::20 using ($0-10):6 with linespoints lw 4 pt 5 ps 1.1 lc rgb "#4C78A8" title "Vanilla OPD", \
     bins every ::21::30 using ($0-20):6 with linespoints lw 4 pt 9 ps 1.1 lc rgb "#54A24B" title "Geometry-corrected OPD", \
     bins every ::31::40 using ($0-30):6 with linespoints lw 4 pt 11 ps 1.1 lc rgb "#F58518" title "Bernoulli OPD", \
     bins every ::41::50 using ($0-40):6 with linespoints lw 4 pt 13 ps 1.1 lc rgb "#E45756" title "SuRe", \
     bins every ::51::60 using ($0-50):6 with linespoints lw 4 pt 3 ps 1.1 lc rgb "#7A5195" title "PowerOPD (matched)"

set output outdir . "/confidence_share_delta_vs_base.png"
set title "Change in generated-token confidence distribution versus Base"
set ylabel "Token-share change vs Base (percentage points)"
set yrange [*:*]
set zeroaxis lc rgb "#555555" lw 1.5
plot bins every ::11::20 using ($0-10):7:xticlabels(3) with linespoints lw 4 pt 5 ps 1.1 lc rgb "#4C78A8" title "Vanilla OPD", \
     bins every ::21::30 using ($0-20):7 with linespoints lw 4 pt 9 ps 1.1 lc rgb "#54A24B" title "Geometry-corrected OPD", \
     bins every ::31::40 using ($0-30):7 with linespoints lw 4 pt 11 ps 1.1 lc rgb "#F58518" title "Bernoulli OPD", \
     bins every ::41::50 using ($0-40):7 with linespoints lw 4 pt 13 ps 1.1 lc rgb "#E45756" title "SuRe", \
     bins every ::51::60 using ($0-50):7 with linespoints lw 4 pt 3 ps 1.1 lc rgb "#7A5195" title "PowerOPD (matched)"

set terminal pdfcairo size 8.2in,4.9in enhanced font "Liberation Serif,10"
set output outdir . "/confidence_token_share.pdf"
set title "Distribution of generated-token confidence"
set ylabel "Share of generated tokens (%)"
set yrange [0:*]
unset zeroaxis
plot bins every ::1::10 using 0:5:xticlabels(3) with linespoints lw 2 pt 7 ps 0.75 lc rgb "#777777" title "Base", \
     bins every ::11::20 using ($0-10):5 with linespoints lw 2 pt 5 ps 0.75 lc rgb "#4C78A8" title "Vanilla OPD", \
     bins every ::21::30 using ($0-20):5 with linespoints lw 2 pt 9 ps 0.75 lc rgb "#54A24B" title "Geometry-corrected OPD", \
     bins every ::31::40 using ($0-30):5 with linespoints lw 2 pt 11 ps 0.75 lc rgb "#F58518" title "Bernoulli OPD", \
     bins every ::41::50 using ($0-40):5 with linespoints lw 2 pt 13 ps 0.75 lc rgb "#E45756" title "SuRe", \
     bins every ::51::60 using ($0-50):5 with linespoints lw 2 pt 3 ps 0.75 lc rgb "#7A5195" title "PowerOPD (matched)"

set output outdir . "/confidence_mean_token_count.pdf"
set title "Generated-token count by confidence"
set ylabel "Mean tokens per response"
plot bins every ::1::10 using 0:6:xticlabels(3) with linespoints lw 2 pt 7 ps 0.75 lc rgb "#777777" title "Base", \
     bins every ::11::20 using ($0-10):6 with linespoints lw 2 pt 5 ps 0.75 lc rgb "#4C78A8" title "Vanilla OPD", \
     bins every ::21::30 using ($0-20):6 with linespoints lw 2 pt 9 ps 0.75 lc rgb "#54A24B" title "Geometry-corrected OPD", \
     bins every ::31::40 using ($0-30):6 with linespoints lw 2 pt 11 ps 0.75 lc rgb "#F58518" title "Bernoulli OPD", \
     bins every ::41::50 using ($0-40):6 with linespoints lw 2 pt 13 ps 0.75 lc rgb "#E45756" title "SuRe", \
     bins every ::51::60 using ($0-50):6 with linespoints lw 2 pt 3 ps 0.75 lc rgb "#7A5195" title "PowerOPD (matched)"

set output outdir . "/confidence_share_delta_vs_base.pdf"
set title "Change in generated-token confidence distribution versus Base"
set ylabel "Token-share change vs Base (percentage points)"
set yrange [*:*]
set zeroaxis lc rgb "#555555" lw 1
plot bins every ::11::20 using ($0-10):7:xticlabels(3) with linespoints lw 2 pt 5 ps 0.75 lc rgb "#4C78A8" title "Vanilla OPD", \
     bins every ::21::30 using ($0-20):7 with linespoints lw 2 pt 9 ps 0.75 lc rgb "#54A24B" title "Geometry-corrected OPD", \
     bins every ::31::40 using ($0-30):7 with linespoints lw 2 pt 11 ps 0.75 lc rgb "#F58518" title "Bernoulli OPD", \
     bins every ::41::50 using ($0-40):7 with linespoints lw 2 pt 13 ps 0.75 lc rgb "#E45756" title "SuRe", \
     bins every ::51::60 using ($0-50):7 with linespoints lw 2 pt 3 ps 0.75 lc rgb "#7A5195" title "PowerOPD (matched)"

unset output
