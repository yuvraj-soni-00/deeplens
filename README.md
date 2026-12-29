# DeepLens

An interactive deep learning lab that runs in the browser. Start with a neuron, trace its arithmetic, then follow the gradient back to the weights. All six architectures use small, deterministic examples so you can reproduce the calculations by hand.

## Run locally

From the repository root, serve the static files with Python 3.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

On Windows, you can use `py` in place of `python`. Open [localhost on port 8000](http://127.0.0.1:8000/). Serve the directory over HTTP so the browser can load ES modules. There is no build step, API key, model download or package installation.

## Try these experiments

| Lab | Experiment |
| --- | --- |
| ANN | Select the second neuron in Hidden 1. Step through the weighted sum, change its first weight from 0.5 to 0.9 and watch the activation change from 0.86 to 1.18. Open the matrix or decision boundary above the canvas. |
| CNN | Pick a feature-map cell to see the input patch. Change stride, padding, channel count or pooling. Follow a kernel derivative through every overlapping patch. |
| RNN | Open Batch view and select step 4. Three padded rows keep their last valid state while the remaining row takes another step. |
| LSTM | Select the forget, input and output gates separately. Compare the cell state and the exposed hidden state. |
| GRU | Change the update bias and inspect how the candidate blends with the old state. In this convention, a larger update gate favors the candidate. |
| Transformer | Compare heads, inspect a softmax row, toggle the causal mask and trace the weighted values. Open Encoder & decoder to compare three attention patterns. |

**Beginner** walks through the computation. **Advanced** adds shapes and gradients. **Revision** collects equations, common mistakes and interview questions. The sidebar includes seven fundamentals lessons, ten numerical playgrounds, model comparisons and eighteen quiz questions.

Use the left and right arrow keys to step through the canvas, Space for playback and Escape to exit full screen. Select a number in the inspector to open its calculation. In a calculation trace, select another operand to follow its dependencies.

## Simulation design

- Each scalar operation records its operands and local derivatives. A reverse pass adds the gradient from each use, including repeated parameters across time or convolution positions.
- The main example uses hand-set parameters. The training tab simulates up to 30 mini-batch updates with SGD or Adam on six illustrative samples. Two different validation samples track loss. Four held-out samples demonstrate testing at the selected update. The main example and timeline remain separate.
- All demonstrations use binary cross-entropy. The transformer is a single four-channel decoder block with a choice of one, two or four heads and a two-token output. Its embedding values are deterministic examples. The encoder–decoder comparison uses separate two-dimensional vectors.
- Recurrent inputs are scalars and the CNN uses one filter. RGB channels are scaled copies for teaching depth. Max pooling takes the first maximum in a tie. ReLU uses a zero derivative at zero.
- The regularization playground uses illustrative curves. The training tab computes its curves directly from the simulated updates. Results have no real-world predictive meaning.
- Theme, learning mode and review progress are stored locally. Inputs, example weights and simulation history stay in memory and reset on reload.

## Tests

With Node.js 22 or later, run the test suite from the repository root.

```sh
npm test
```

The tests check derivatives against central differences, causal masking, shared parameters, pooling ties, training and evaluation isolation, and rendering of the teaching views.

## Source guide

| File | Responsibility |
| --- | --- |
| `dist/engine.js` | Computation graph, model definitions, synthetic samples and optimizer steps |
| `dist/views.js` | Network diagrams, playback stages and inspectors |
| `dist/derivations.js` | Arithmetic walkthroughs and backward-pass equations |
| `dist/lessons.js` | Theory, fundamentals and questions |
| `dist/practice.js` | Playgrounds, batch examples, comparison and quiz views |
| `dist/app.js` | Navigation, editing, playback, training and evaluation controls |
| `dist/ui.js`, `dist/style.css` | Shared interface components, charts and layout |
| `tests/simulation.test.js` | Dependency-free Node tests |

## Credits

DM Sans and DM Mono are bundled under the SIL Open Font License. Icons use Lucide. Their license notices are included in [dist/assets](dist/assets).
