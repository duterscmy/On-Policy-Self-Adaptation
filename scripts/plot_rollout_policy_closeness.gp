if (!exists("data_dir")) data_dir = "results/qwen3-1.7b-4b-vanilla-vs-bernoulli-rollout-closeness/analysis"
if (!exists("out_dir")) out_dir = data_dir

set datafile separator comma
set datafile columnheaders
set border linewidth 1.2
set grid ytics lc rgb "#d9d9d9"
set key opaque box width -2
set tics font ",11"
set xlabel font ",12"
set ylabel font ",12"
set title font ",14"

set terminal pngcairo size 900,600 enhanced font "DejaVu Sans,12"
set output out_dir . "/01_teacher_relative_rollout_likelihood.png"
set title "Teacher-relative likelihood of generated rollouts"
set ylabel "Mean token log p_T - log p_base"
set xlabel "Rollout-generating policy"
set xtics ("Vanilla OPD" 1, "Bernoulli OPD" 2)
set xrange [0.4:2.6]
set style data boxplot
set style boxplot nooutliers
set style fill solid 0.55 border -1
set boxwidth 0.45
set arrow 1 from graph 0, first 0 to graph 1, first 0 nohead dt 2 lc rgb "#333333"
plot data_dir . "/sequence_metrics.csv" using (strcol(1) eq "vanilla" ? 1 : 1/0):10 lc rgb "#4472c4" notitle, \
     data_dir . "/sequence_metrics.csv" using (strcol(1) eq "bernoulli" ? 2 : 1/0):10 lc rgb "#c55a11" notitle
unset arrow 1

set terminal pngcairo size 1400,560 enhanced font "DejaVu Sans,11"
set output out_dir . "/02_topk_overlap.png"
set multiplot layout 1,2 title "Distributional overlap on identical on-policy prefixes" font ",15"
set xlabel "K"
set ylabel "Top-K vocabulary overlap"
set xtics (1,5,10,20)
set xrange [0:21]
set yrange [0:1]
set title "Vanilla OPD rollouts"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "vanilla" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "vanilla" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "vanilla" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"
set title "Bernoulli OPD rollouts"
plot data_dir . "/topk_overlap.csv" using (strcol(1) eq "bernoulli" && strcol(2) eq "own_vs_base" ? $3 : 1/0):4 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "trained vs base", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "bernoulli" && strcol(2) eq "own_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "trained vs teacher", \
     data_dir . "/topk_overlap.csv" using (strcol(1) eq "bernoulli" && strcol(2) eq "base_vs_teacher" ? $3 : 1/0):4 with linespoints lw 2 pt 9 dt 2 lc rgb "#666666" title "base vs teacher"
unset multiplot

set terminal pngcairo size 1800,570 enhanced font "DejaVu Sans,11"
set output out_dir . "/03_teacher_direction_by_confidence.png"
set multiplot layout 1,3 title "How Vanilla and Bernoulli change decoding across base-confidence bins" font ",15"
set xrange [-0.4:9.4]
set xtics rotate by -45 ("0.0-0.1" 0, "0.1-0.2" 1, "0.2-0.3" 2, "0.3-0.4" 3, "0.4-0.5" 4, "0.5-0.6" 5, "0.6-0.7" 6, "0.7-0.8" 7, "0.8-0.9" 8, "0.9-1.0" 9)
set xlabel "Base-student confidence p_S0(y_t)"
set title "Direction alignment"
set ylabel "Teacher-direction alignment (%)"
set yrange [0:100]
plot data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq "vanilla" ? int($0)%10 : 1/0):5 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "Vanilla OPD", \
     data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq "bernoulli" ? int($0)%10 : 1/0):5 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "Bernoulli OPD"
set title "Teacher-gap reduction"
set ylabel "Mean reduction in |p_T-p|"
set yrange [*:*]
plot data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq "vanilla" ? int($0)%10 : 1/0):6 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "Vanilla OPD", \
     data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq "bernoulli" ? int($0)%10 : 1/0):6 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "Bernoulli OPD"
set title "Absolute probability update"
set ylabel "Mean |p_method-p_base|"
plot data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq "vanilla" ? int($0)%10 : 1/0):8 with linespoints lw 2 pt 7 lc rgb "#4472c4" title "Vanilla OPD", \
     data_dir . "/confidence_bin_metrics.csv" using (strcol(1) eq "bernoulli" ? int($0)%10 : 1/0):8 with linespoints lw 2 pt 5 lc rgb "#c55a11" title "Bernoulli OPD"
unset multiplot
