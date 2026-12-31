OUT ?= ../figs
FIGS := fig_overview fig_array_align fig_uarch_ivfs fig_timing

all: $(FIGS:%=$(OUT)/%.pdf)

$(OUT)/%.pdf: %.tex figstyle.tex
	pdflatex -interaction=nonstopmode -halt-on-error $< >/dev/null || (tail -30 $*.log; false)
	mkdir -p $(OUT)
	mv $*.pdf $@

clean:
	rm -f *.aux *.log *.pdf

.PHONY: all clean
