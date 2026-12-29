# Third-party notices

krata is released under the MIT license in [LICENSE](LICENSE). It includes parts of two other MIT-licensed projects.

| Project | What is here |
|---|---|
| [Strata](https://github.com/Niko1221/Strata), copyright (c) 2026 Niko1221 and the Strata contributors | The `.patch` files under `kernels/active_moe/strata/` change Strata's source and quote parts of it |
| [ggml](https://github.com/ggml-org/ggml), copyright (c) The ggml authors | The IQ2 and IQ3 grid and sign tables in `kernels/active_moe/iq_formats.cuh`, copied from `ggml-common.h` |

Both use the MIT license:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
