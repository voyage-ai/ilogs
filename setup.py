from setuptools import Extension, setup

# The package holds only what ilogs needs at run time (the API, the GPU engine and the CPU arithmetic coder); the research
# code lives in research/compress. The C extensions below are the range coder, CDF and drafts (_native), the zip copy
# parse (_dedupf), the zip tokenizer (_tok) and the classifiers' n-gram lookup (_ngram); ilogs/cpu/invariant/kernels.c is compiled at first use instead.
C11 = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"]
setup(
    ext_modules=[
        Extension("ilogs._native",  # range coder, CDF, bits, CPU drafts, copy parse
                  sources=[f"ilogs/native/{f}.c" for f in ("module", "cdf", "range", "bits", "draft", "dedup")],
                  extra_compile_args=C11 + ["-fno-fast-math", "-ffp-contract=off"]),
        Extension("ilogs._dedupf", sources=["ilogs/native/dedup_fast.c"],  # zip copy parse, prefetched table
                  extra_compile_args=["-O3", "-std=gnu11", "-Wall", "-Wextra"]),
        Extension("ilogs._ngram", sources=["ilogs/native/ngram.c"], depends=["ilogs/native/ngram_classes.h"],  # ilogs.classify
                  extra_compile_args=C11 + ["-ffp-contract=off"], extra_link_args=["-lm"]),
        Extension("ilogs._tok", sources=["ilogs/native/tok.c"],  # zip tokenizer
                  extra_compile_args=C11, extra_link_args=["-pthread"]),
    ],
)
