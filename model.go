// Copyright 2026 The Markov Transformer Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"hash/fnv"
	"math"
	"math/rand"
)

const (
	// Width is the word-vector size.
	Width = 64
	// Hidden is the feed-forward width, four times Width as in the transformer.
	Hidden = 4 * Width
	// Experts is the number of feed-forward weight sets. A hash of the
	// causal context picks one of them.
	Experts = 256
	// Tau scales dot products in the next-vector loss.
	Tau = 0.1
)

// peScale puts sinusoidal positions on a similar scale to a unit word vector.
// A raw sinusoid has norm sqrt(Width/2); this factor brings that norm near 1.
var peScale = float32(math.Sqrt(2 / float64(Width)))

// Model is one transformer block.
//
//	H = causalSelfAttention(X)          // Q = K = V = word vector + position
//	Y = FFN[hash(context so far)](H)    // 256 feed-forward sets
//
// There are no query, key, or value projection matrices. The feed-forward
// set is a hash of the words in the causal context. Y is trained to point
// at the next word's vector.
type Model struct {
	w1, b1, w2, b2     []float32
	dw1, db1, dw2, db2 []float32
	mw1, mb1, mw2, mb2 []float32
	vw1, vb1, vw2, vb2 []float32
	step               [Experts]uint32
	seen               [Experts]bool
	used               []int

	// Forward workspace. T is the context length the buffers were built for.
	T            int
	x, h, attn   []float32
	z, y, dy, dr []float32
	logits       []float32
}

// NewModel returns a block with He-initialized feed-forward weights.
func NewModel(seed int64) *Model {
	n1 := Experts * Hidden * Width
	n2 := Experts * Width * Hidden
	nb1 := Experts * Hidden
	nb2 := Experts * Width
	m := &Model{
		w1:   make([]float32, n1),
		b1:   make([]float32, nb1),
		w2:   make([]float32, n2),
		b2:   make([]float32, nb2),
		dw1:  make([]float32, n1),
		db1:  make([]float32, nb1),
		dw2:  make([]float32, n2),
		db2:  make([]float32, nb2),
		mw1:  make([]float32, n1),
		mb1:  make([]float32, nb1),
		mw2:  make([]float32, n2),
		mb2:  make([]float32, nb2),
		vw1:  make([]float32, n1),
		vb1:  make([]float32, nb1),
		vw2:  make([]float32, n2),
		vb2:  make([]float32, nb2),
		used: make([]int, 0, Experts),
		z:    make([]float32, Hidden),
		y:    make([]float32, Width),
		dy:   make([]float32, Width),
		dr:   make([]float32, Hidden),
	}
	rng := rand.New(rand.NewSource(seed))
	s1 := float32(math.Sqrt(2 / float64(Width)))
	for i := range m.w1 {
		m.w1[i] = float32(rng.NormFloat64()) * s1
	}
	s2 := float32(math.Sqrt(2 / float64(Hidden)))
	for i := range m.w2 {
		m.w2[i] = float32(rng.NormFloat64()) * s2
	}
	return m
}

// Parameters is the number of trained feed-forward weights.
func (m *Model) Parameters() int {
	return Experts * (Hidden*Width + Hidden + Width*Hidden + Width)
}

// Predict runs attention over the context and the feed-forward set selected
// by expert[len-1]. It returns the predicted next vector.
func (m *Model) Predict(vectors [][Width]float32, expert []byte) [Width]float32 {
	t := len(vectors)
	if t == 0 || len(expert) < t {
		panic("empty context")
	}
	m.attend(vectors)
	var y [Width]float32
	e := int(expert[t-1])
	m.ffn(e, m.h[(t-1)*Width:t*Width], m.z, y[:])
	return y
}

// Loss is the mean sampled-softmax loss of one window.
// vectors has length T+1: positions 0..T-1 predict vectors[t+1].
// neg[t] holds negative word vectors for that position.
// expert[t] selects the feed-forward set at position t.
func (m *Model) Loss(vectors [][Width]float32, expert []byte, neg [][][Width]float32) float32 {
	return m.forward(vectors, expert, neg, false, 1)
}

// Accumulate adds the mean window gradient into the parameter gradients.
// gradScale should be 1/batch when several windows are averaged.
// The returned loss is the unscaled mean negative log likelihood.
func (m *Model) Accumulate(vectors [][Width]float32, expert []byte, neg [][][Width]float32, gradScale float32) float32 {
	return m.forward(vectors, expert, neg, true, gradScale)
}

// ZeroGrad clears gradients of experts that were used since the last call.
func (m *Model) ZeroGrad() {
	n1 := Hidden * Width
	n2 := Width * Hidden
	for _, e := range m.used {
		clear(m.dw1[e*n1 : (e+1)*n1])
		clear(m.db1[e*Hidden : (e+1)*Hidden])
		clear(m.dw2[e*n2 : (e+1)*n2])
		clear(m.db2[e*Width : (e+1)*Width])
		m.seen[e] = false
	}
	m.used = m.used[:0]
}

// ScaleGrad multiplies the gradients of experts used since the last ZeroGrad.
func (m *Model) ScaleGrad(s float32) {
	n1 := Hidden * Width
	n2 := Width * Hidden
	for _, e := range m.used {
		scaleSlice(m.dw1[e*n1:(e+1)*n1], s)
		scaleSlice(m.db1[e*Hidden:(e+1)*Hidden], s)
		scaleSlice(m.dw2[e*n2:(e+1)*n2], s)
		scaleSlice(m.db2[e*Width:(e+1)*Width], s)
	}
}

func scaleSlice(g []float32, s float32) {
	for i := range g {
		g[i] *= s
	}
}

// Update applies Adam to the experts that received gradient.
// maxNorm <= 0 disables gradient clipping.
func (m *Model) Update(lr, maxNorm float32) {
	if maxNorm > 0 {
		m.clip(maxNorm)
	}
	n1 := Hidden * Width
	n2 := Width * Hidden
	for _, e := range m.used {
		m.step[e]++
		t := m.step[e]
		adam(m.w1[e*n1:(e+1)*n1], m.dw1[e*n1:(e+1)*n1], m.mw1[e*n1:(e+1)*n1], m.vw1[e*n1:(e+1)*n1], lr, t)
		adam(m.b1[e*Hidden:(e+1)*Hidden], m.db1[e*Hidden:(e+1)*Hidden], m.mb1[e*Hidden:(e+1)*Hidden], m.vb1[e*Hidden:(e+1)*Hidden], lr, t)
		adam(m.w2[e*n2:(e+1)*n2], m.dw2[e*n2:(e+1)*n2], m.mw2[e*n2:(e+1)*n2], m.vw2[e*n2:(e+1)*n2], lr, t)
		adam(m.b2[e*Width:(e+1)*Width], m.db2[e*Width:(e+1)*Width], m.mb2[e*Width:(e+1)*Width], m.vb2[e*Width:(e+1)*Width], lr, t)
	}
}

func (m *Model) forward(vectors [][Width]float32, expert []byte, neg [][][Width]float32, backward bool, gradScale float32) float32 {
	t := len(vectors) - 1
	if t < 1 || len(expert) < t || len(neg) != t {
		panic("bad window")
	}
	m.attend(vectors[:t])
	scale := gradScale / float32(t)
	var loss float32
	for i := 0; i < t; i++ {
		e := int(expert[i])
		if e < 0 || e >= Experts {
			panic("expert out of range")
		}
		h := m.h[i*Width : (i+1)*Width]
		m.ffn(e, h, m.z, m.y)
		loss += m.vectorLoss(m.y, vectors[i+1], neg[i])
		if backward {
			for d := 0; d < Width; d++ {
				m.dy[d] *= scale
			}
			m.note(e)
			m.ffnBackward(e, h, m.z)
		}
	}
	return loss / float32(t)
}

func (m *Model) attend(vectors [][Width]float32) {
	t := len(vectors)
	if m.T != t || m.h == nil {
		m.T = t
		m.x = make([]float32, t*Width)
		m.h = make([]float32, t*Width)
		m.attn = make([]float32, t*t)
	}
	for i := 0; i < t; i++ {
		encode(m.x[i*Width:(i+1)*Width], i, vectors[i])
	}
	for i := 0; i < t; i++ {
		xi := m.x[i*Width : (i+1)*Width]
		row := m.attn[i*t : (i+1)*t]
		var max float32
		for j := 0; j <= i; j++ {
			xj := m.x[j*Width : (j+1)*Width]
			var d float32
			for k := 0; k < Width; k++ {
				d += xi[k] * xj[k]
			}
			row[j] = d
			if j == 0 || d > max {
				max = d
			}
		}
		var sum float32
		for j := 0; j <= i; j++ {
			e := float32(math.Exp(float64(row[j] - max)))
			row[j] = e
			sum += e
		}
		inv := 1 / sum
		hi := m.h[i*Width : (i+1)*Width]
		for k := range hi {
			hi[k] = 0
		}
		for j := 0; j <= i; j++ {
			a := row[j] * inv
			row[j] = a
			xj := m.x[j*Width : (j+1)*Width]
			for k := 0; k < Width; k++ {
				hi[k] += a * xj[k]
			}
		}
	}
}

func encode(dst []float32, pos int, src [Width]float32) {
	for i := 0; i < Width; i += 2 {
		denom := math.Pow(10000, float64(i)/float64(Width))
		angle := float64(pos) / denom
		dst[i] = src[i] + peScale*float32(math.Sin(angle))
		dst[i+1] = src[i+1] + peScale*float32(math.Cos(angle))
	}
}

func (m *Model) ffn(e int, h, z, y []float32) {
	w1 := m.w1[e*Hidden*Width : (e+1)*Hidden*Width]
	b1 := m.b1[e*Hidden : (e+1)*Hidden]
	for k := 0; k < Hidden; k++ {
		s := b1[k]
		row := w1[k*Width : (k+1)*Width]
		for d := 0; d < Width; d++ {
			s += row[d] * h[d]
		}
		z[k] = s
	}
	w2 := m.w2[e*Width*Hidden : (e+1)*Width*Hidden]
	b2 := m.b2[e*Width : (e+1)*Width]
	for d := 0; d < Width; d++ {
		s := b2[d]
		row := w2[d*Hidden : (d+1)*Hidden]
		for k := 0; k < Hidden; k++ {
			if z[k] > 0 {
				s += row[k] * z[k]
			}
		}
		y[d] = s
	}
}

func (m *Model) ffnBackward(e int, h, z []float32) {
	w2 := m.w2[e*Width*Hidden : (e+1)*Width*Hidden]
	dw2 := m.dw2[e*Width*Hidden : (e+1)*Width*Hidden]
	clear(m.dr)
	for d := 0; d < Width; d++ {
		dy := m.dy[d]
		m.db2[e*Width+d] += dy
		row := w2[d*Hidden : (d+1)*Hidden]
		drow := dw2[d*Hidden : (d+1)*Hidden]
		for k := 0; k < Hidden; k++ {
			r := z[k]
			if r < 0 {
				r = 0
			}
			drow[k] += dy * r
			m.dr[k] += row[k] * dy
		}
	}
	dw1 := m.dw1[e*Hidden*Width : (e+1)*Hidden*Width]
	for k := 0; k < Hidden; k++ {
		if z[k] <= 0 {
			continue
		}
		g := m.dr[k]
		m.db1[e*Hidden+k] += g
		drow := dw1[k*Width : (k+1)*Width]
		for d := 0; d < Width; d++ {
			drow[d] += g * h[d]
		}
	}
}

// vectorLoss scores y against the true next vector and a set of negatives.
// Squared error is the wrong target here: the conditional mean of unrelated
// word vectors sits near the origin and does not name a word. The softmax
// pushes y toward the observed next vector and away from the others.
func (m *Model) vectorLoss(y []float32, pos [Width]float32, neg [][Width]float32) float32 {
	n := 1 + len(neg)
	if cap(m.logits) < n {
		m.logits = make([]float32, n)
	}
	logits := m.logits[:n]
	l0 := dot(y, pos[:]) / Tau
	logits[0] = l0
	for i := range neg {
		logits[i+1] = dot(y, neg[i][:]) / Tau
	}
	max := logits[0]
	for _, v := range logits[1:] {
		if v > max {
			max = v
		}
	}
	var sum float32
	for i, v := range logits {
		e := float32(math.Exp(float64(v - max)))
		logits[i] = e
		sum += e
	}
	loss := -(l0 - max) + float32(math.Log(float64(sum)))
	invTau := float32(1 / Tau)
	p0 := logits[0] / sum
	for d := 0; d < Width; d++ {
		m.dy[d] = (p0 - 1) * pos[d] * invTau
	}
	for i := range neg {
		c := logits[i+1] / sum * invTau
		for d := 0; d < Width; d++ {
			m.dy[d] += c * neg[i][d]
		}
	}
	return loss
}

func (m *Model) note(e int) {
	if !m.seen[e] {
		m.seen[e] = true
		m.used = append(m.used, e)
	}
}

func (m *Model) clip(maxNorm float32) {
	var ss float64
	n1 := Hidden * Width
	n2 := Width * Hidden
	add := func(g []float32) {
		for _, v := range g {
			ss += float64(v) * float64(v)
		}
	}
	for _, e := range m.used {
		add(m.dw1[e*n1 : (e+1)*n1])
		add(m.db1[e*Hidden : (e+1)*Hidden])
		add(m.dw2[e*n2 : (e+1)*n2])
		add(m.db2[e*Width : (e+1)*Width])
	}
	norm := math.Sqrt(ss)
	if norm == 0 || norm <= float64(maxNorm) {
		return
	}
	scale := float32(float64(maxNorm) / norm)
	scaleS := func(g []float32) {
		for i := range g {
			g[i] *= scale
		}
	}
	for _, e := range m.used {
		scaleS(m.dw1[e*n1 : (e+1)*n1])
		scaleS(m.db1[e*Hidden : (e+1)*Hidden])
		scaleS(m.dw2[e*n2 : (e+1)*n2])
		scaleS(m.db2[e*Width : (e+1)*Width])
	}
}

func adam(param, grad, mom, vel []float32, lr float32, t uint32) {
	const (
		b1  = 0.9
		b2  = 0.999
		eps = 1e-8
	)
	bc1 := 1 - float32(math.Pow(b1, float64(t)))
	bc2 := 1 - float32(math.Pow(b2, float64(t)))
	for i := range param {
		g := grad[i]
		mom[i] = b1*mom[i] + (1-b1)*g
		vel[i] = b2*vel[i] + (1-b2)*g*g
		mhat := mom[i] / bc1
		vhat := vel[i] / bc2
		param[i] -= lr * mhat / (float32(math.Sqrt(float64(vhat))) + eps)
	}
}

// fillExperts writes the feed-forward set for each position. The set at i is
// a hash of words[:i+1], so the whole causal context chooses the weights and
// an earlier word changes the choice. A zero byte separates words.
func fillExperts(words []string, dst []byte) {
	if len(dst) < len(words) {
		panic("expert buffer is short")
	}
	h := fnv.New64a()
	var sep [1]byte
	for i, w := range words {
		_, _ = h.Write(sep[:])
		_, _ = h.Write([]byte(w))
		dst[i] = byte(h.Sum64() % uint64(Experts))
	}
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
