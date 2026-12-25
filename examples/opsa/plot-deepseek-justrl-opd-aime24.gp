if (!exists("DATA")) DATA = "/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/results/deepseek-justrl-opd-aime24-avg32.tsv"
if (!exists("OUTPUT")) OUTPUT = "/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/results/deepseek-justrl-opd-aime24-avg32.png"

set terminal pngcairo size 1500,900 noenhanced font "DejaVu Sans,18"
set output OUTPUT
set datafile separator "\t"
set title "AIME24 AVG@32 during OPD training\nDeepSeek-R1-Distill-Qwen-1.5B student / JustRL-DeepSeek-1.5B teacher"
set xlabel "Evaluation step (zero-based)"
set ylabel "AIME24 AVG@32 accuracy (%)"
set grid xtics ytics back lc rgb "#dddddd"
set border linewidth 1.2
set key top left opaque box spacing 1.2
set xrange [0:*]
set yrange [25:52]
set xtics 100
set ytics 5

plot \
  DATA using (strcol(1) eq "vanilla_opd" ? $2 : 1/0):3 with linespoints lw 3 pt 7 ps 0.75 lc rgb "#0072B2" title "Vanilla OPD", \
  DATA using (strcol(1) eq "geometry_corrected_opd" ? $2 : 1/0):3 with linespoints lw 3 pt 5 ps 0.75 lc rgb "#D55E00" title "Geometry-corrected OPD", \
  DATA using (strcol(1) eq "bernoulli_opd" ? $2 : 1/0):3 with linespoints lw 3 pt 9 ps 0.75 lc rgb "#009E73" title "Bernoulli OPD"
