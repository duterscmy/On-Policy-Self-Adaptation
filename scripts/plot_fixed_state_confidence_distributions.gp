if (!exists("confidence_csv")) confidence_csv = "fixed_confidence_bins.csv"
if (!exists("updates_csv")) updates_csv = "fixed_base_bin_updates.csv"
if (!exists("out_dir")) out_dir = "."

set datafile separator comma
set terminal pngcairo size 1800,1050 enhanced font "Arial,19"
set border linewidth 1.5
set grid ytics lc rgb "#dddddd" lw 1
set key outside top center horizontal maxrows 2
set xrange [-0.35:9.35]
set xtics rotate by -30 right
set xtics ("0.0-0.1" 0, "0.1-0.2" 1, "0.2-0.3" 2, "0.3-0.4" 3, "0.4-0.5" 4, "0.5-0.6" 5, "0.6-0.7" 6, "0.7-0.8" 7, "0.8-0.9" 8, "0.9-1.0" 9)

set output out_dir."/fixed_state_confidence_distribution.png"
set title "Confidence on identical fixed trajectories and sampled tokens"
set xlabel "Model confidence on the fixed sampled token"
set ylabel "Share of fixed tokens (%)"
plot confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "base" ? column(5) : 1/0) with linespoints lw 3 pt 7 ps 1.0 lc rgb "#666666" title "Base", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(5) : 1/0) with linespoints lw 3 pt 5 ps 1.0 lc rgb "#4472C4" title "Vanilla", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(5) : 1/0) with linespoints lw 3 pt 9 ps 1.0 lc rgb "#70AD47" title "Geometry", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(5) : 1/0) with linespoints lw 3 pt 11 ps 1.0 lc rgb "#ED7D31" title "Bernoulli", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(5) : 1/0) with linespoints lw 3 pt 13 ps 1.0 lc rgb "#C00000" title "SuRe", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(5) : 1/0) with linespoints lw 3 pt 3 ps 1.0 lc rgb "#7A5195" title "PowerOPD (matched)"

set output out_dir."/fixed_state_confidence_delta_vs_base.png"
set title "Fixed-state confidence redistribution versus Base"
set xlabel "Model confidence on the fixed sampled token"
set ylabel "Change in token share (percentage points)"
set zeroaxis lw 1.5 lc rgb "#555555"
plot confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(7) : 1/0) with linespoints lw 3 pt 5 ps 1.0 lc rgb "#4472C4" title "Vanilla", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(7) : 1/0) with linespoints lw 3 pt 9 ps 1.0 lc rgb "#70AD47" title "Geometry", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(7) : 1/0) with linespoints lw 3 pt 11 ps 1.0 lc rgb "#ED7D31" title "Bernoulli", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(7) : 1/0) with linespoints lw 3 pt 13 ps 1.0 lc rgb "#C00000" title "SuRe", \
     confidence_csv every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(7) : 1/0) with linespoints lw 3 pt 3 ps 1.0 lc rgb "#7A5195" title "PowerOPD (matched)"

set terminal pngcairo size 1900,760 enhanced font "Arial,17"
set output out_dir."/fixed_state_teacher_alignment_by_base_confidence.png"
set multiplot layout 1,2 title "Updates on identical states, grouped by Base confidence" font ",21"
set xlabel "Base-student confidence on the sampled token"
set title "Teacher-direction alignment"
set ylabel "Alignment (%)"
set yrange [0:100]
plot updates_csv every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(9) : 1/0) with linespoints lw 3 pt 5 lc rgb "#4472C4" title "Vanilla", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(9) : 1/0) with linespoints lw 3 pt 9 lc rgb "#70AD47" title "Geometry", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(9) : 1/0) with linespoints lw 3 pt 11 lc rgb "#ED7D31" title "Bernoulli", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(9) : 1/0) with linespoints lw 3 pt 13 lc rgb "#C00000" title "SuRe", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(9) : 1/0) with linespoints lw 3 pt 3 lc rgb "#7A5195" title "PowerOPD (matched)"
set title "Teacher probability-gap reduction"
set ylabel "Mean |p_T-p_base| - |p_T-p_method|"
set yrange [*:*]
set zeroaxis lw 1.2 lc rgb "#555555"
plot updates_csv every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(10) : 1/0) with linespoints lw 3 pt 5 lc rgb "#4472C4" title "Vanilla", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(10) : 1/0) with linespoints lw 3 pt 9 lc rgb "#70AD47" title "Geometry", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(10) : 1/0) with linespoints lw 3 pt 11 lc rgb "#ED7D31" title "Bernoulli", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(10) : 1/0) with linespoints lw 3 pt 13 lc rgb "#C00000" title "SuRe", \
     updates_csv every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(10) : 1/0) with linespoints lw 3 pt 3 lc rgb "#7A5195" title "PowerOPD (matched)"
unset multiplot
