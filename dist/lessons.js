import {ico,btn,note,esc} from './ui.js'
import {models} from './engine.js'
export const lessons={
ANN:{
  name:'Artificial Neural Network',icon:'Network',tag:'Dense layers',
  intro:'Follow a signal from the input features to a prediction.',
  why:'A single linear classifier can only draw a straight decision boundary. By stacking neurons with nonlinear activations, we can combine simple boundaries into more flexible ones.',
  example:'Imagine estimating whether a student will pass from three scaled values for attendance, practice and sleep. A hidden neuron combines those features. Later neurons combine earlier patterns. These example weights illustrate the arithmetic and have no real predictive meaning.',
  steps:['Multiply each input by its connection weight. Add the bias once per receiving neuron.','Apply an activation to each sum. ReLU passes positive scores through and returns zero for negative ones.','Repeat for the next layer. A final sigmoid turns a single logit into a probability.','Calculate loss from the probability and the target. Reverse the chain rule to assign each parameter a gradient.'],
  math:['z = Wx + b','a = φ(z)','δ = (Wᵀδ_next) ⊙ φ′(z)','∂L/∂W = δ xᵀ   ·   ∂L/∂b = δ'],
  shape:'A layer with n inputs and m outputs uses an m × n matrix and m biases. For a batch of B rows, Y = φ(XWᵀ + b) has shape B × m.',
  good:'Flexible for fixed-size features and tabular data.',limit:'Dense layers grow quickly and have no built-in sense of spatial or temporal order.',
  myth:'Stacking only linear layers still gives one affine transformation. The activation is what enables nonlinear boundaries.',
  try:'Change a hidden bias until its ReLU becomes zero. In Backpropagation, check the gradients into that neuron.',
  quiz:[['Three inputs feed four dense neurons. How many trainable numbers, including biases?',['12','16','7'],1,'Each neuron has 3 weights and 1 bias. Four neurons use 4 × 4 = 16 parameters.'],['What happens to the local ReLU derivative for z = −2?',['It is 0','It is −2','It is 1'],0,'The negative side of ReLU is flat.'],['Why can stacking two linear layers fail to improve expressiveness?',['Weights cannot be negative','They collapse to a single affine map','They always overfit'],1,'W₂(W₁x + b₁) + b₂ can be rewritten as Wx + b.']]},
CNN:{
  name:'Convolutional Neural Network',icon:'Grid3X3',tag:'Spatial patterns',intro:'Slide a filter across an image and see how local patterns become features.',
  why:'A pattern such as a vertical edge can occur anywhere. Reusing one small filter lets us look for it across the entire image without a separate set of weights at each location.',
  example:'The grid represents a small grayscale image. The center column is bright. The example filter rewards a bright stripe with dark neighbors. Select a feature-map cell to see its receptive field.',
  steps:['Choose a patch under the filter. Padding adds a border of zeros and stride controls how far the filter moves.','Multiply aligned entries, sum across all channels, add one bias and apply the activation. Deep learning libraries usually call this cross-correlation operation convolution.','Global pooling summarizes the map. Flattening instead keeps each location as a separate feature.','On the reverse pass, accumulate contributions from every patch that used each weight. Max pooling routes a gradient to the selected maximum.'],
  math:['O = ⌊(N + 2P − K) / S⌋ + 1','zᵢⱼ = b + Σ Kᵤᵥ꜀ Xᵢₛ₊ᵤ,ⱼₛ₊ᵥ,꜀','∂L/∂K = Σᵢⱼ δᵢⱼ · patchᵢⱼ'],
  shape:'Input H × W × C. One K × K × C filter yields a single map. F filters produce Oₕ × O𝓌 × F with (K²C + 1)F parameters. This lab uses one filter.',
  good:'Weight sharing works well for images, medical scans and local signal patterns.',limit:'A small receptive field initially misses distant relationships. Pooling can discard precise location.',
  myth:'An RGB filter spans all three input channels. It sums them into one output per location. Three input channels do not require three output maps.',
  try:'Switch the input to RGB and count the terms for one cell. Compare a stride of 1 with 2.',
  quiz:[['How many values does one 3 × 3 RGB filter multiply per position?',['3','9','27'],2,'The filter covers 9 pixels in each of 3 channels.'],['What is the output width for N = 5, K = 3, stride 2 and no padding?',['2','3','4'],0,'The filter starts at columns 1 and 3.'],['Where does a max-pool gradient go for a unique maximum?',['All entries equally','Only the maximum','Only the minimum'],1,'Only the selected maximum influences the pooled value locally.']]},
RNN:{
  name:'Recurrent Neural Network',icon:'Repeat',tag:'Sequential memory',intro:'Follow a hidden state across timesteps with shared weights.',
  why:'Two sequences may contain identical items in different orders. A recurrent network carries a summary of the past into the next step so order affects the result.',
  example:'In “I love machine learning”, the state after “machine” already reflects “I love”. Each sample in a batch gets a separate state. At timestep 1, the first token of each sentence is processed in parallel.',
  steps:['Initialize each sample’s hidden state to zero.','At time t, combine the current input with the previous state using the same matrices as at every other step.','Pass the result through tanh and carry this state forward. The lab uses the last state for classification.','Backpropagation through time (BPTT) traverses the unrolled steps in reverse. Contributions to each shared weight add together.'],
  math:['hₜ = tanh(Wxₜ + Uhₜ₋₁ + b)','δₜ = (gₜ + Uᵀδₜ₊₁) ⊙ (1 − hₜ²)','∂L/∂U = Σₜ δₜ hₜ₋₁ᵀ'],
  shape:'For input B × T × D, one timestep receives B × D. Hidden state is B × H. W is H × D and U is H × H. Here gₜ is the direct gradient from an output at t.',
  good:'Useful for short sensor streams and ordered observations with a compact running state.',limit:'Repeated Jacobian products can shrink or amplify gradients. Steps within a sequence depend on earlier ones.',
  myth:'Four samples in a batch do not send four words into one scalar input. They occupy four rows and share weights, while each row keeps its own state.',
  try:'Open the batch view. Advance time and watch shorter rows preserve their last valid state while the remaining rows update.',
  quiz:[['For four sentences and a hidden size of 8, what shape is hₜ?',['4 × 8','1 × 8','8 × 8'],0,'Each sample needs its own 8-number state.'],['What changes across timesteps in a vanilla RNN?',['The learned matrix dimensions','The hidden state','The shared parameter set'],1,'The input and state change while the parameters are reused.'],['What can many small derivatives in a chain cause?',['Gradient explosion','Extra timesteps','Vanishing gradients'],2,'Multiplication by many factors smaller than one can drive the gradient toward zero.']]},
LSTM:{
  name:'Long Short-Term Memory',icon:'Layers',tag:'Gated cell state',intro:'Watch information move through the forget, input and output gates.',
  why:'A vanilla RNN repeatedly transforms its entire state. The LSTM adds a cell state with an additive route so selected information can persist over more steps.',
  example:'A long sentence may introduce a subject early and require its number much later. A memory channel can keep that feature even while the visible hidden state changes.',
  steps:['The forget gate f selects how much old cell memory to retain.','The input gate i controls how much of the candidate g is written.','Add the retained and new information. The output gate o exposes part of the bounded cell as the next hidden state.','The backward pass follows both the cell and hidden-state paths. The direct cell path scales by f. Gate dependencies create additional paths.'],
  math:['f, i, o = σ(W[xₜ, hₜ₋₁] + b)  (separate weights)','g = tanh(Wg[xₜ, hₜ₋₁] + bg)','cₜ = f ⊙ cₜ₋₁ + i ⊙ g','hₜ = o ⊙ tanh(cₜ)','∂cₜ/∂cₜ₋₁ = f  (direct path)'],
  shape:'With B samples and H hidden units, h and c each have shape B × H. The four projections use 4H(D + H + 1) parameters in the single-bias convention.',
  good:'Useful for longer time series and sequence labeling with selective memory.',limit:'Four projections per step cost more than a vanilla RNN. Long-term retention is learned, never guaranteed.',
  myth:'Closing the output gate can hide information without erasing the cell. Forget and output gates have different jobs.',
  try:'Lower the output gate bias. Compare the cell value with the hidden state, then trace their gradients.',
  quiz:[['Which gate controls old cell retention?',['Input','Forget','Output'],1,'The old memory term is f ⊙ cₜ₋₁.'],['If the output gate approaches zero, what happens?',['The cell must reset','The hidden output approaches zero','The input gate becomes 1'],1,'hₜ = o ⊙ tanh(cₜ). The cell can remain nonzero.'],['What is the direct derivative from the previous to the current cell?',['The forget gate','The output gate','The candidate'],0,'Holding the gates fixed, the old cell is multiplied by f.']]},
GRU:{
  name:'Gated Recurrent Unit',icon:'GitFork',tag:'Gated updates',intro:'See how reset and update gates blend a candidate with memory.',
  why:'A GRU selectively carries information through time using a single state and two gates. It offers a smaller gated alternative to the LSTM.',
  example:'A sensor changes direction. A small reset gate can reduce the effect of earlier motion when proposing the next state. The update gate controls whether that proposal is adopted.',
  steps:['Compute the update gate z and reset gate r from the current input and old state.','Apply r to the previous state before the candidate projection in this variant.','Blend the previous state and the candidate using z as the fraction of new information.','Trace the direct carry path and the paths through the gates. Add derivatives from all uses of each shared parameter.'],
  math:['z, r = σ(W[xₜ, hₜ₋₁] + b)  (separate weights)','g = tanh(Wxₜ + U(r ⊙ hₜ₋₁) + b)','hₜ = (1 − z) ⊙ hₜ₋₁ + z ⊙ g','Direct carry derivative = 1 − z'],
  shape:'Hidden state B × H. Three projections use 3H(D + H + 1) trainable numbers with one bias per unit per projection.',
  good:'Compact recurrent model for sequence tasks and smaller latency budgets.',limit:'No separately exposed cell memory. Recurrent steps are still sequential.',
  myth:'Some references reverse the role of z. Check the equation before interpreting a large gate value. Here z near one favors new information.',
  try:'Compare all three recurrent networks on the same sequence. Inspect the update gate when the input changes sign.',
  quiz:[['In this lab, z = 0 means what?',['Keep the previous state','Use only the candidate','Set the hidden state to zero'],0,'The previous state has coefficient 1 − z.'],['Which gate changes the past information used in the candidate?',['Output','Reset','Forget'],1,'The reset gate filters the old state before candidate projection.'],['How many recurrent states does a standard GRU carry?',['Two','Three','One'],2,'It carries h without a separate cell state.']]},
Transformer:{
  name:'Transformer',icon:'Waypoints',tag:'Self-attention',intro:'Inspect the attention paths that mix information between tokens.',
  why:'Attention creates direct links between visible positions. A decoder can compute all positions of a known training sequence in parallel with a causal mask. Generating a new sequence still takes successive steps.',
  example:'For “The cat sat on the”, the last token can use information from “cat”. This toy decoder scores just two possible continuations, mat and rug. Its hand-set numbers demonstrate mechanics, not language understanding.',
  steps:['Add a position vector to each token embedding. Normalize and project into queries, keys and values.','For each head, compare every visible key with a query. Divide by the square root of head width, mask future positions and apply softmax.','Mix the value vectors, join heads, project and add the skip connection. Apply a second pre-normalized feed-forward block with another skip.','Normalize the final position and predict between two outcomes. Gradients split over the residual and transformed paths. Masked scores get zero gradient.'],
  math:['S = QKᵀ / √dₕ + mask','A = softmax(S)  ·  head = AV','R = X + Concat(heads)Wₒ','Y = R + FFN(LayerNorm(R))','∂L/∂sᵢ = aᵢ(gᵢ − Σⱼ aⱼgⱼ)'],
  shape:'T tokens × 4 channels. With two heads, Q, K and V each have T × 2 values per head. Attention is T × T per head. g is the upstream derivative of one attention row.',
  good:'Direct context mixing for language and many other sequence tasks.',limit:'Dense attention has quadratic score count in sequence length. A high attention weight alone does not explain a prediction.',
  myth:'Encoders can attend to both sides. Causal decoders hide later tokens. In encoder–decoder cross-attention, queries come from the decoder and keys and values from the encoder.',
  try:'Select the second token. Disable the mask, then switch heads. Inspect how visible keys and softmax weights change.',
  quiz:[['Why divide by √dₕ?',['Create positions','Limit growth of score variance','Guarantee equal attention'],1,'The scaling helps prevent large dot products from saturating softmax.'],['What shape is one self-attention score matrix for 5 tokens?',['5 × 5','5 × 2','2 × 2'],0,'One row per query and one column per key.'],['What does a causal mask do to a future key?',['Gives it a negative probability','Copies it','Makes its attention weight zero'],2,'Removing the score before softmax is equivalent to using negative infinity.']]}
}
export function theory(m,brief=false){
  const l=lessons[m]
  return `<div class="reading"><p>${l.why}</p>${brief?'':note(l.example,'BookOpen')+`<h3>How it works</h3><ol>${l.steps.map(x=>'<li>'+x+'</li>').join('')}</ol>`}
  <h3>Key equations</h3><div class="formula">${l.math.join('<br>')}</div><small>σ is sigmoid · ⊙ is element-wise multiplication · δ is a gradient with respect to a pre-activation.</small>
  <h3>Shapes and parameters</h3><p>${l.shape}</p><h3>Where it works</h3><p>${l.good} ${l.limit}</p>${note(l.myth,'Info')}<h3>Try it</h3><p>${l.try}</p></div>`
}
export const foundations=[
 ['Neuron','A neuron makes a weighted sum of inputs and adds a bias. The bias shifts the result even when every input is zero.','z = Σᵢ xᵢwᵢ + b','With x = [2, 3], w = [0.5, −1] and b = 1, the result is 1 − 3 + 1 = −1.','model:ANN','Inspect a neuron'],
 ['Tensors & shapes','A scalar is one number. A vector collects numbers. A matrix stacks rows. A tensor can have more axes, such as batch, time and feature.','(B × D) · (D × H) = B × H','Four independent samples with three features each form a 4 × 3 matrix. A 3 × 2 projection gives two outputs for each sample.','lab:3','Multiply matrices'],
 ['Activation','A nonlinear function decides how a score moves forward. A derivative controls how gradients move back.','ReLU(z) = max(0, z)','A negative score becomes zero. Its derivative is zero there, so this example cannot update its incoming weights through that path.','lab:0','Change the activation'],
 ['Loss','Loss measures disagreement with the target. A sigmoid produces a probability between zero and one. Cross-entropy penalizes confident mistakes.','L = −y ln p − (1−y) ln(1−p)','When y = 1, p = 0.9 costs about 0.105. At p = 0.1 it costs about 2.303.','lab:1','Compare losses'],
 ['Gradient & chain rule','The gradient tells how loss changes locally. Multiply derivatives along each path and add contributions where paths meet.','∂L/∂w = (∂L/∂a)(∂a/∂z)(∂z/∂w)','For z = wx, a = ReLU(z), L = a², x = 2 and w = 1, the derivative is 4 × 1 × 2 = 8.','lab:8','Explore gradients'],
 ['Optimization','An optimizer uses gradients to move parameters toward lower loss. A learning rate controls step size.','w_new = w − η ∂L/∂w','If w = 1, η = 0.1 and the gradient is 8, the new weight is 0.2. A large step can overshoot.','lab:2','Compare optimizers'],
 ['Generalization','Train on examples, choose settings using validation results, then evaluate on held-out test data. Testing keeps the model fixed.','Accuracy = correct / total','Memorizing training examples may give low training loss while validation loss rises. Try stopping before that happens.','lab:4','Explore overfitting']]

