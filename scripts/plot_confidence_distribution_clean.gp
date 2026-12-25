if (!exists("datafile")) datafile = "confidence_bins.csv"
if (!exists("out_dir")) out_dir = "."

set datafile separator comma
set terminal pngcairo size 1800,1050 enhanced font "Arial,20"
set border linewidth 1.5
set grid ytics lc rgb "#dddddd" lw 1
set key outside top center horizontal maxrows 2
set xrange [-0.35:9.35]
set xtics rotate by -30 right
set xtics ("0.0-0.1" 0, "0.1-0.2" 1, "0.2-0.3" 2, "0.3-0.4" 3, "0.4-0.5" 4, "0.5-0.6" 5, "0.6-0.7" 6, "0.7-0.8" 7, "0.8-0.9" 8, "0.9-1.0" 9)
set xlabel "Sampled-token confidence p_S(y_t)"

set output out_dir."/confidence_token_share_clean.png"
set title "Generated-token confidence distribution"
set ylabel "Share of generated tokens (%)"
plot datafile every ::1 using (int($0)%10):(strcol(1) eq "base" ? column(5) : 1/0) with linespoints lw 3 pt 7 ps 1.1 lc rgb "#666666" title "Base", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(5) : 1/0) with linespoints lw 3 pt 5 ps 1.1 lc rgb "#4472C4" title "Vanilla", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(5) : 1/0) with linespoints lw 3 pt 9 ps 1.1 lc rgb "#70AD47" title "Geometry", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(5) : 1/0) with linespoints lw 3 pt 11 ps 1.1 lc rgb "#ED7D31" title "Bernoulli", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(5) : 1/0) with linespoints lw 3 pt 13 ps 1.1 lc rgb "#C00000" title "SuRe", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(5) : 1/0) with linespoints lw 3 pt 3 ps 1.1 lc rgb "#7A5195" title "PowerOPD (matched)"

set output out_dir."/confidence_mean_token_count_clean.png"
set title "Generated-token count by confidence"
set ylabel "Mean tokens per response"
plot datafile every ::1 using (int($0)%10):(strcol(1) eq "base" ? column(6) : 1/0) with linespoints lw 3 pt 7 ps 1.1 lc rgb "#666666" title "Base", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(6) : 1/0) with linespoints lw 3 pt 5 ps 1.1 lc rgb "#4472C4" title "Vanilla", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(6) : 1/0) with linespoints lw 3 pt 9 ps 1.1 lc rgb "#70AD47" title "Geometry", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(6) : 1/0) with linespoints lw 3 pt 11 ps 1.1 lc rgb "#ED7D31" title "Bernoulli", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(6) : 1/0) with linespoints lw 3 pt 13 ps 1.1 lc rgb "#C00000" title "SuRe", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(6) : 1/0) with linespoints lw 3 pt 3 ps 1.1 lc rgb "#7A5195" title "PowerOPD (matched)"

set output out_dir."/confidence_share_delta_vs_base_clean.png"
set title "Change in confidence distribution versus Base"
set ylabel "Change in token share (percentage points)"
set zeroaxis lw 1.5 lc rgb "#555555"
plot datafile every ::1 using (int($0)%10):(strcol(1) eq "vanilla" ? column(7) : 1/0) with linespoints lw 3 pt 5 ps 1.1 lc rgb "#4472C4" title "Vanilla", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "geometry" ? column(7) : 1/0) with linespoints lw 3 pt 9 ps 1.1 lc rgb "#70AD47" title "Geometry", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "bernoulli" ? column(7) : 1/0) with linespoints lw 3 pt 11 ps 1.1 lc rgb "#ED7D31" title "Bernoulli", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "sure" ? column(7) : 1/0) with linespoints lw 3 pt 13 ps 1.1 lc rgb "#C00000" title "SuRe", \
     datafile every ::1 using (int($0)%10):(strcol(1) eq "power" ? column(7) : 1/0) with linespoints lw 3 pt 3 ps 1.1 lc rgb "#7A5195" title "PowerOPD (matched)"
