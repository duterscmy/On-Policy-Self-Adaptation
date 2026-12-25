if (!exists("input")) input = "average_gradient_by_probability.csv"
if (!exists("outdir")) outdir = "."

set datafile separator comma
set encoding utf8
set border 3 linewidth 1.2
set tics nomirror out
set grid ytics lc rgb "#D9D9D9" lw 1
set key opaque noenhanced samplen 1.3 spacing 1.15
set style fill solid 0.90 border rgb "white"
set boxwidth 0.72
set xlabel "Student sampled-token probability  p_S(y_t)"
set ylabel "Mean gradient-proxy magnitude per token"
set xtics rotate by 0 center
set yrange [0:*]

set terminal pngcairo size 2100,1300 enhanced font "Liberation Serif,22"
set output outdir . "/average_gradient_vanilla.png"
set title "Vanilla OPD"
plot input every ::1 using 4:xticlabels(1) with boxes lc rgb "#4C78A8" notitle

set output outdir . "/average_gradient_bernoulli.png"
set title "Bernoulli OPD"
plot input every ::1 using 5:xticlabels(1) with boxes lc rgb "#F58518" notitle

set output outdir . "/average_gradient_geometry.png"
set title "Geometry-corrected OPD"
plot input every ::1 using 7:xticlabels(1) with boxes lc rgb "#54A24B" notitle

set output outdir . "/average_gradient_balanced_bernoulli.png"
set title "Balanced Bernoulli OPD (alpha=0.5)"
plot input every ::1 using 6:xticlabels(1) with boxes lc rgb "#B279A2" notitle

set output outdir . "/average_gradient_sure.png"
set title "SuRe (alpha=1)"
plot input every ::1 using 8:xticlabels(1) with boxes lc rgb "#E45756" notitle

set terminal pngcairo size 2700,1470 enhanced font "Liberation Serif,22"
set output outdir . "/average_gradient_all_methods.png"
set title "Average per-token gradient proxy by student probability"
set style data histograms
set style histogram clustered gap 1
set boxwidth 0.90
set key top right horizontal maxrows 2
plot input every ::1 using 4:xticlabels(1) title "Vanilla OPD" lc rgb "#4C78A8", \
     '' every ::1 using 5 title "Bernoulli OPD" lc rgb "#F58518", \
     '' every ::1 using 6 title "Balanced Bernoulli" lc rgb "#B279A2", \
     '' every ::1 using 7 title "Geometry-corrected OPD" lc rgb "#54A24B", \
     '' every ::1 using 8 title "SuRe (alpha=1)" lc rgb "#E45756"

set terminal pdfcairo size 7.2in,4.3in enhanced font "Liberation Serif,10"
set key opaque noenhanced samplen 1.3 spacing 1.15
set style data boxes
set boxwidth 0.72
set output outdir . "/average_gradient_vanilla.pdf"
set title "Vanilla OPD"
plot input every ::1 using 4:xticlabels(1) with boxes lc rgb "#4C78A8" notitle

set output outdir . "/average_gradient_bernoulli.pdf"
set title "Bernoulli OPD"
plot input every ::1 using 5:xticlabels(1) with boxes lc rgb "#F58518" notitle

set output outdir . "/average_gradient_geometry.pdf"
set title "Geometry-corrected OPD"
plot input every ::1 using 7:xticlabels(1) with boxes lc rgb "#54A24B" notitle

set output outdir . "/average_gradient_balanced_bernoulli.pdf"
set title "Balanced Bernoulli OPD (alpha=0.5)"
plot input every ::1 using 6:xticlabels(1) with boxes lc rgb "#B279A2" notitle

set output outdir . "/average_gradient_sure.pdf"
set title "SuRe (alpha=1)"
plot input every ::1 using 8:xticlabels(1) with boxes lc rgb "#E45756" notitle

set terminal pdfcairo size 9in,4.9in enhanced font "Liberation Serif,10"
set output outdir . "/average_gradient_all_methods.pdf"
set title "Average per-token gradient proxy by student probability"
set style data histograms
set style histogram clustered gap 1
set boxwidth 0.90
set key top right horizontal maxrows 2
plot input every ::1 using 4:xticlabels(1) title "Vanilla OPD" lc rgb "#4C78A8", \
     '' every ::1 using 5 title "Bernoulli OPD" lc rgb "#F58518", \
     '' every ::1 using 6 title "Balanced Bernoulli" lc rgb "#B279A2", \
     '' every ::1 using 7 title "Geometry-corrected OPD" lc rgb "#54A24B", \
     '' every ::1 using 8 title "SuRe (alpha=1)" lc rgb "#E45756"

unset output
