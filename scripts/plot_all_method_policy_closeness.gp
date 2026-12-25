if (!exists("data_dir")) data_dir = "."
if (!exists("out_dir")) out_dir = data_dir
if (!exists("show_reference")) show_reference = 1

set datafile separator comma
set datafile columnheaders
set border linewidth 1.2
set grid ytics lc rgb "#d9d9d9"
set key opaque box width -2
set tics font ",11"
set xlabel font ",12"
set ylabel font ",12"
set title font ",14"

set terminal pngcairo size 1200,650 enhanced font "DejaVu Sans,12"
set output out_dir . "/01_teacher_relative_rollout_likelihood.png"
set title "Teacher-relative likelihood of generated rollouts"
set ylabel "Mean token log p_T - log p_base"
set xlabel "Rollout-generating policy"
if (show_reference) {
    set xtics ("Vanilla" 1, "GC" 2, "Bernoulli" 3, "SuRe" 4, "Power-matched" 5, "Power-reference" 6)
    set xrange [0.4:6.6]
} else {
    set xtics ("Vanilla" 1, "GC" 2, "Bernoulli" 3, "SuRe" 4, "Power-matched" 5)
    set xrange [0.4:5.6]
}
set style data boxplot
set style boxplot nooutliers
set style fill solid 0.55 border -1
set boxwidth 0.5
set arrow 1 from graph 0, first 0 to graph 1, first 0 nohead dt 2 lc rgb "#333333"
plot data_dir . "/sequence_metrics.csv" using (strcol(1) eq "vanilla" ? 1 : 1/0):10 lc rgb "#4472c4" notitle, \
     data_dir . "/sequence_metrics.csv" using (strcol(1) eq "geometry" ? 2 : 1/0):10 lc rgb "#70ad47" notitle, \
     data_dir . "/sequence_metrics.csv" using (strcol(1) eq "bernoulli" ? 3 : 1/0):10 lc rgb "#c55a11" notitle, \
     data_dir . "/sequence_metrics.csv" using (strcol(1) eq "sure" ? 4 : 1/0):10 lc rgb "#a5a5a5" notitle, \
     data_dir . "/sequence_metrics.csv" using (strcol(1) eq "power" ? 5 : 1/0):10 lc rgb "#8064a2" notitle, \
     data_dir . "/sequence_metrics.csv" using (strcol(1) eq "power_reference" ? 6 : 1/0):10 lc rgb "#4bacc6" notitle
unset arrow 1

set terminal pngcairo size 1800,1050 enhanced font "DejaVu Sans,11"
set output out_dir . "/02_topk_overlap.png"
set multiplot layout 2,3 title "Distributional overlap on identical prefixes" font ",16"
set xlabel "K"
set ylabel "Top-K vocabulary overlap"
set xtics (1,5,10,20)
set xrange [0:21]
set yrange [0:1]

set title "Vanilla OPD"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "vanilla" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "vanilla" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "vanilla" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"

set title "Geometry-corrected OPD"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "geometry" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "geometry" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "geometry" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"

set title "Bernoulli OPD"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "bernoulli" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "bernoulli" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "bernoulli" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"

set title "SuRe"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "sure" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "sure" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "sure" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"

set title "PowerOPD (update-matched)"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "power" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "power" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "power" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"

if (show_reference) {
    set title "PowerOPD (reference-recipe, step 1499)"
    plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "power_reference" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
         data_dir . "/topk_overlap.csv" using (strcol(1) eq "power_reference" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
         data_dir . "/topk_overlap.csv" using (strcol(1) eq "power_reference" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"
} else {
    unset border
    unset tics
    unset xlabel
    unset ylabel
    unset key
    set title ""
    plot NaN notitle
}
unset multiplot

set border linewidth 1.2
set tics font ",11"
set key opaque box width -2
set terminal pngcairo size 1900,620 enhanced font "DejaVu Sans,11"
set output out_dir . "/03_teacher_direction_by_confidence.png"
method_list = show_reference ? "vanilla geometry bernoulli sure power power_reference" : "vanilla geometry bernoulli sure power"
set multiplot layout 1,3 title "Policy movement across Base-confidence bins" font ",16"
set xrange [-0.4:9.4]
set xtics rotate by -45 ("0.0-0.1" 0, "0.1-0.2" 1, "0.2-0.3" 2, "0.3-0.4" 3, "0.4-0.5" 4, "0.5-0.6" 5, "0.6-0.7" 6, "0.7-0.8" 7, "0.8-0.9" 8, "0.9-1.0" 9)
set xlabel "Base confidence p_S0(y_t)"
set title "Direction alignment"
set ylabel "Teacher-direction alignment (%)"
set yrange [0:100]
plot for [m in method_list] data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq m ? int($0)%10 : 1/0):5 with linespoints lw 2 pt 7 title m
set title "Teacher-gap reduction"
set ylabel "Mean reduction in |p_T-p|"
set yrange [*:*]
plot for [m in method_list] data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq m ? int($0)%10 : 1/0):6 with linespoints lw 2 pt 7 title m
set title "Absolute probability update"
set ylabel "Mean |p_method-p_base|"
plot for [m in method_list] data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq m ? int($0)%10 : 1/0):8 with linespoints lw 2 pt 7 title m
unset multiplot
