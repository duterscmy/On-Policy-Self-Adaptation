# Paper-ready 1x3 figure for Vanilla OPD gradient imbalance.
# Input statistics are computed on fixed Qwen3-1.7B student rollouts scored by
# Qwen3-4B-Instruct-2507. The common factor of two in the full-logit L1 norm is
# omitted from the gradient proxy in both panels (b) and (c).

if (!exists("datafile")) datafile = "vanilla_opd_gradient_imbalance.csv"
if (!exists("outfile")) outfile = "vanilla_opd_gradient_imbalance_1x3.pdf"

set terminal pdfcairo enhanced color font "DejaVu Sans,16" size 15in,5.2in
set output outfile
set datafile separator comma

blue = "#2B6CB0"
blue_dark = "#194E80"
grid_color = "#D9E1EA"
text_color = "#17212B"

set style fill solid 0.92 border rgb blue_dark
set boxwidth 0.78 relative
set border 3 linewidth 1.4 linecolor rgb text_color
set grid ytics linewidth 0.8 linecolor rgb grid_color back
set key off
set tics textcolor rgb text_color
set xtics rotate by -38 right font ",12" scale 0
set ytics font ",14" scale 0.6
set xlabel "Student sampled-token probability  p_{S}(y_{t})" font ",15" offset 0,-0.7 textcolor rgb text_color
set title font ",18" offset 0,0.4 textcolor rgb text_color
set ylabel font ",15" offset 0.2,0 textcolor rgb text_color

set multiplot layout 1,3 margins 0.055,0.99,0.19,0.91 spacing 0.055,0.045

set title "(a) Sampled-token distribution"
set ylabel "Share of sampled tokens (%)"
set yrange [0:80]
set ytics 20
plot datafile using 1:3:xticlabels(2) with boxes linecolor rgb blue, \
     '' using 1:($3+3.2):($1==9 ? sprintf("%.1f%%",$3) : "") \
        with labels font ",13" textcolor rgb text_color

set title "(b) Mean gradient magnitude"
set ylabel "Mean  |A_{t}|(1-p_{S})"
set yrange [0:2.12]
set ytics 0.5
plot datafile using 1:4:xticlabels(2) with boxes linecolor rgb blue, \
     '' using 1:($4+0.09):($1==0 ? sprintf("%.2f",$4) : \
        ($1==9 ? sprintf("%.3f",$4) : "")) \
        with labels font ",13" textcolor rgb text_color

set title "(c) Total gradient mass"
set ylabel "Share of total  |A_{t}|(1-p_{S})  (%)"
set yrange [0:24]
set ytics 5
plot datafile using 1:5:xticlabels(2) with boxes linecolor rgb blue, \
     '' using 1:($5+1.0):($1==0 || $1==9 ? sprintf("%.1f%%",$5) : "") \
        with labels font ",13" textcolor rgb text_color

unset multiplot
unset output
