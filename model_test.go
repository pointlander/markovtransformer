// Copyright 2026 The Markov Transformer Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

func TestWordVector(t *testing.T) {
	a := wordVector("Hamlet")
	b := wordVector("Hamlet")
	c := wordVector("hamlet")
	var ss float32
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("vector is not a function of the spelling")
		}
		ss += a[i] * a[i]
	}
	if math.Abs(float64(ss-1)) > 1e-5 {
		t.Fatalf("norm^2 = %v", ss)
	}
	if dot(a[:], c[:]) > 0.9 {
		t.Fatal("different spellings collapsed")
	}
}

func TestTokenize(t *testing.T) {
	got := tokenize("To be, or not to be.")
	want := []string{"To", "be", "or", "not", "to", "be"}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("got %v", got)
	}
	got = tokenize("my love’s gain")
	if strings.Join(got, " ") != "my love’s gain" {
		t.Fatalf("got %v", got)
	}
	text := "header\n*** START OF THE PROJECT GUTENBERG EBOOK FOO ***\nHello world.\n*** END OF THE PROJECT GUTENBERG EBOOK FOO ***\nlicense"
	got = tokenize(stripGutenberg(text))
	if strings.Join(got, " ") != "Hello world" {
		t.Fatalf("got %v", got)
	}
}

func TestLoadShakespeare(t *testing.T) {
	c, err := Load("pg100.txt")
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Seq) < 500_000 {
		t.Fatalf("words = %d", len(c.Seq))
	}
	if len(c.Vocab) < 10_000 || len(c.Vocab) >= len(c.Seq) {
		t.Fatalf("vocab = %d words = %d", len(c.Vocab), len(c.Seq))
	}
	id, ok := c.Index["the"]
	if !ok {
		t.Fatal("missing the")
	}
	v := c.Vector[id]
	var ss float32
	for _, x := range v {
		ss += x * x
	}
	if math.Abs(float64(ss-1)) > 1e-4 {
		t.Fatalf("norm^2 = %v", ss)
	}
	if c.VectorOf("the") != v {
		t.Fatal("VectorOf mismatch")
	}
	found := map[string]bool{}
	for _, id := range c.Common {
		if id < 0 || id >= len(c.Vocab) {
			t.Fatalf("common id %d", id)
		}
		found[c.Vocab[id]] = true
	}
	if !found["the"] || !found["and"] {
		names := make([]string, len(c.Common))
		for i, id := range c.Common {
			names[i] = c.Vocab[id]
		}
		t.Fatalf("common words = %v", names)
	}
}

func TestParameters(t *testing.T) {
	m := NewModel(1)
	want := Experts * (Hidden*Width + Hidden + Width*Hidden + Width)
	if m.Parameters() != want {
		t.Fatalf("got %d want %d", m.Parameters(), want)
	}
}

func TestScoresAreRawDots(t *testing.T) {
	m := NewModel(1)
	m.attend([][Width]float32{wordVector("alpha"), wordVector("beta")})
	var s10, s11 float32
	for k := 0; k < Width; k++ {
		s10 += m.x[Width+k] * m.x[k]
		s11 += m.x[Width+k] * m.x[Width+k]
	}
	if math.Abs(float64(m.attn[0]-1)) > 1e-5 {
		t.Fatalf("first position weight %v", m.attn[0])
	}
	if m.attn[1] != 0 {
		t.Fatalf("future weight %v", m.attn[1])
	}
	mx := s10
	if s11 > mx {
		mx = s11
	}
	e0 := math.Exp(float64(s10 - mx))
	e1 := math.Exp(float64(s11 - mx))
	sum := e0 + e1
	got := m.attn[m.T]
	if math.Abs(float64(got)-e0/sum) > 1e-5 {
		t.Fatalf("attn %v want %v", got, e0/sum)
	}
	a0 := m.attn[m.T]
	a1 := m.attn[m.T+1]
	for k := 0; k < Width; k++ {
		want := a0*m.x[k] + a1*m.x[Width+k]
		if math.Abs(float64(m.h[Width+k]-want)) > 1e-5 {
			t.Fatalf("h is not the attention mixture")
		}
	}
	if math.Abs(float64(rowSum(m, 0)-1)) > 1e-5 || math.Abs(float64(rowSum(m, 1)-1)) > 1e-5 {
		t.Fatalf("weights do not sum to 1: %v %v", rowSum(m, 0), rowSum(m, 1))
	}

	h0 := append([]float32(nil), m.h[:Width]...)
	m.attend([][Width]float32{wordVector("alpha"), wordVector("gamma")})
	for k := 0; k < Width; k++ {
		if m.h[k] != h0[k] {
			t.Fatalf("future token changed an earlier state at %d", k)
		}
	}
}

func TestResidualKeepsWord(t *testing.T) {
	m := NewModel(1)
	clear(m.w1)
	clear(m.w2)
	clear(m.b1)
	clear(m.b2)
	for e := 0; e < Experts; e++ {
		for d := 0; d < Width; d++ {
			m.w1[(e*Hidden+d)*Width+d] = 1
			m.b1[e*Hidden+d] = 8
			m.w2[(e*Width+d)*Hidden+d] = 1
			m.b2[e*Width+d] = -8
		}
	}
	words := []string{"red", "cat"}
	y := m.Predict(vectorsOf(words), expertsOf(words))
	m.attend(vectorsOf(words))
	word := wordVector("cat")
	for d := 0; d < Width; d++ {
		want := residualScale*word[d] + m.h[Width+d]
		if math.Abs(float64(y[d]-want)) > 1e-4 {
			t.Fatalf("dim %d got %v want %v", d, y[d], want)
		}
	}
}

func TestContextChangesAttention(t *testing.T) {
	m := NewModel(1)
	m.attend([][Width]float32{wordVector("red"), wordVector("cat")})
	ha := append([]float32(nil), m.h[Width:2*Width]...)
	m.attend([][Width]float32{wordVector("blue"), wordVector("cat")})
	var diff float64
	for k := 0; k < Width; k++ {
		d := float64(ha[k] - m.h[Width+k])
		diff += d * d
	}
	if diff < 1e-8 {
		t.Fatalf("different histories produced the same state: %v", diff)
	}
}

func TestContextHashSelectsExpert(t *testing.T) {
	same := make([]byte, 2)
	again := make([]byte, 2)
	fillExperts([]string{"red", "cat"}, same)
	fillExperts([]string{"red", "cat"}, again)
	if same[0] != again[0] || same[1] != again[1] {
		t.Fatal("context hash is not deterministic")
	}
	prefix := make([]byte, 1)
	fillExperts([]string{"red"}, prefix)
	if same[0] != prefix[0] {
		t.Fatal("earlier position changed when a later word was added")
	}
	other := make([]byte, 2)
	fillExperts([]string{"blue", "cat"}, other)
	if same[1] != other[1] {
		t.Fatal("a word before the suffix changed the expert")
	}
	longL := make([]byte, 3)
	longR := make([]byte, 3)
	fillExperts([]string{"alpha", "red", "cat"}, longL)
	fillExperts([]string{"omega", "red", "cat"}, longR)
	if longL[1] != longR[1] || longL[2] != longR[2] {
		t.Fatal("a word before the suffix changed a later expert")
	}
	var left, right []string
	var el, er byte
	for i := 0; i < 64; i++ {
		last := "cat"
		otherLast := "sat"
		if i > 0 {
			last = string(rune('a' + i))
			otherLast = last + "x"
		}
		left = []string{"red", last}
		right = []string{"red", otherLast}
		bufL := make([]byte, len(left))
		bufR := make([]byte, len(right))
		fillExperts(left, bufL)
		fillExperts(right, bufR)
		el, er = bufL[len(bufL)-1], bufR[len(bufR)-1]
		if el != er {
			break
		}
	}
	if el == er {
		t.Fatal("the most recent word did not change the expert")
	}

	m := NewModel(1)
	clear(m.w1)
	clear(m.w2)
	clear(m.b1)
	clear(m.b2)
	for d := 0; d < Width; d++ {
		m.b2[int(el)*Width+d] = float32(d + 1)
		m.b2[int(er)*Width+d] = -1
	}
	y := m.Predict(vectorsOf(left), expertsOf(left))
	for d := 0; d < Width; d++ {
		if y[d] != float32(d+1) {
			t.Fatalf("expert %d dim %d got %v", el, d, y[d])
		}
	}
	y = m.Predict(vectorsOf(right), expertsOf(right))
	for d := 0; d < Width; d++ {
		if y[d] != -1 {
			t.Fatalf("expert %d dim %d got %v", er, d, y[d])
		}
	}
}

func expertsOf(words []string) []byte {
	e := make([]byte, len(words))
	fillExperts(words, e)
	return e
}

func vectorsOf(words []string) [][Width]float32 {
	v := make([][Width]float32, len(words))
	for i, w := range words {
		v[i] = wordVector(w)
	}
	return v
}

func TestGradient(t *testing.T) {
	m := NewModel(3)
	words := []string{"red", "blue", "cat", "sat"}
	vecs := vectorsOf(words)
	expert := expertsOf(words[:3])
	neg := make([][][Width]float32, 3)
	for i := range neg {
		neg[i] = [][Width]float32{wordVector("dog"), wordVector("the")}
	}
	m.ZeroGrad()
	analyticLoss := m.Accumulate(vecs, expert, neg, 1)
	if analyticLoss <= 0 || math.IsNaN(float64(analyticLoss)) {
		t.Fatalf("loss %v", analyticLoss)
	}
	only := m.Loss(vecs, expert, neg)
	if math.Abs(float64(analyticLoss-only)) > 1e-5 {
		t.Fatalf("loss mismatch accumulate %v loss %v", analyticLoss, only)
	}

	e := int(expert[len(expert)-1])
	checkAt(t, m, vecs, expert, neg, m.b2, m.db2, e*Width+3)

	kActive := -1
	for k := 0; k < Hidden; k++ {
		if m.z[k] > 0.2 {
			kActive = k
			break
		}
	}
	if kActive < 0 {
		t.Fatal("no active hidden unit far from the kink")
	}
	checkAt(t, m, vecs, expert, neg, m.w1, m.dw1, e*Hidden*Width+kActive*Width)

	dIn := make([][Width]float32, len(expert))
	dPos := make([][Width]float32, len(expert))
	dNeg := make([][][Width]float32, len(neg))
	for i := range neg {
		dNeg[i] = make([][Width]float32, len(neg[i]))
	}
	full := func() float32 { return m.Loss(vecs, expert, neg) }
	m.ZeroGrad()
	m.forward(vecs, expert, neg, true, 1, false, dIn, dPos, dNeg)
	checkCoord(t, full, vecs, 0, 0, dIn[0][0])
	checkCoord(t, full, vecs, len(vecs)-1, 1, dPos[len(expert)-1][1])

	last := func() float32 {
		return m.forward(vecs, expert, neg, false, 1, true, nil, nil, nil)
	}
	m.ZeroGrad()
	m.forward(vecs, expert, neg, true, 1, true, dIn, dPos, dNeg)
	checkCoord(t, last, vecs, 0, 2, dIn[0][2])
	checkCoord(t, last, vecs, len(vecs)-1, 0, dPos[len(expert)-1][0])
	bIdx := e*Width + 3
	analytic := m.db2[bIdx]
	const eps = 1e-3
	m.b2[bIdx] += eps
	lp := last()
	m.b2[bIdx] -= 2 * eps
	lm := last()
	m.b2[bIdx] += eps
	numeric := (lp - lm) / (2 * eps)
	diff := math.Abs(float64(analytic - numeric))
	denom := math.Max(1e-4, math.Max(math.Abs(float64(analytic)), math.Abs(float64(numeric))))
	if diff/denom > 0.05 {
		t.Fatalf("last-position b2 analytic %v numeric %v", analytic, numeric)
	}

	before := vecs[len(vecs)-1]
	tableVecs := append([][Width]float32(nil), vecs...)
	table := NewWordTable(tableVecs)
	var gss float32
	for _, g := range dPos[len(expert)-1] {
		gss += g * g
	}
	if gss == 0 {
		t.Fatal("target gradient is zero")
	}
	table.Add(len(vecs)-1, dPos[len(expert)-1])
	table.Update(1e-2)
	if table.V[len(vecs)-1] == before {
		t.Fatal("embedding did not move")
	}
	var ss float64
	for _, x := range table.V[len(vecs)-1] {
		ss += float64(x) * float64(x)
	}
	if math.Abs(ss-1) > 1e-5 {
		t.Fatalf("updated norm^2 = %v", ss)
	}
}

func checkAt(t *testing.T, m *Model, vecs [][Width]float32, expert []byte, neg [][][Width]float32, param, grad []float32, idx int) {
	t.Helper()
	m.ZeroGrad()
	m.Accumulate(vecs, expert, neg, 1)
	analytic := grad[idx]
	const eps = 1e-3
	param[idx] += eps
	lp := m.Loss(vecs, expert, neg)
	param[idx] -= 2 * eps
	lm := m.Loss(vecs, expert, neg)
	param[idx] += eps
	numeric := (lp - lm) / (2 * eps)
	diff := math.Abs(float64(analytic - numeric))
	denom := math.Max(1e-4, math.Max(math.Abs(float64(analytic)), math.Abs(float64(numeric))))
	if diff/denom > 0.05 {
		t.Fatalf("analytic %v numeric %v", analytic, numeric)
	}
}

func checkCoord(t *testing.T, loss func() float32, vecs [][Width]float32, pos, dim int, analytic float32) {
	t.Helper()
	const eps = 1e-3
	vecs[pos][dim] += eps
	lp := loss()
	vecs[pos][dim] -= 2 * eps
	lm := loss()
	vecs[pos][dim] += eps
	numeric := (lp - lm) / (2 * eps)
	diff := math.Abs(float64(analytic - numeric))
	denom := math.Max(1e-4, math.Max(math.Abs(float64(analytic)), math.Abs(float64(numeric))))
	if diff/denom > 0.05 {
		t.Fatalf("pos %d dim %d analytic %v numeric %v", pos, dim, analytic, numeric)
	}
}

func TestOverfitContext(t *testing.T) {
	m := NewModel(1)
	words := []string{"red", "blue", "cat", "sat", "ran"}
	vec := map[string][Width]float32{}
	for _, w := range words {
		vec[w] = wordVector(w)
	}
	win := func(seq ...string) ([][Width]float32, []byte, [][][Width]float32) {
		v := make([][Width]float32, len(seq))
		f := expertsOf(seq[:len(seq)-1])
		n := make([][][Width]float32, len(seq)-1)
		for i, w := range seq {
			v[i] = vec[w]
		}
		for i := 0; i < len(seq)-1; i++ {
			for _, w := range words {
				if w != seq[i+1] {
					n[i] = append(n[i], vec[w])
				}
			}
		}
		return v, f, n
	}
	v1, f1, n1 := win("red", "cat", "sat")
	v2, f2, n2 := win("blue", "cat", "ran")
	if f1[len(f1)-1] != f2[len(f2)-1] {
		t.Fatal("contexts that end on the same word landed on different experts")
	}

	const steps = 200
	lr := float32(0.05)
	var first, last float32
	for step := 0; step < steps; step++ {
		m.ZeroGrad()
		loss := m.AccumulateEmbed(v1, f1, n1, 0.5, true, nil, nil, nil)
		loss += m.AccumulateEmbed(v2, f2, n2, 0.5, true, nil, nil, nil)
		loss /= 2
		if step == 0 {
			first = loss
		}
		last = loss
		m.Update(lr, 0)
	}
	if last > first*0.25 {
		t.Fatalf("loss did not fall enough: start %v end %v", first, last)
	}
	if got := nearestWord(words, m.Predict(v1[:len(v1)-1], f1)); got != "sat" {
		t.Fatalf("red cat -> %s, want sat", got)
	}
	if got := nearestWord(words, m.Predict(v2[:len(v2)-1], f2)); got != "ran" {
		t.Fatalf("blue cat -> %s, want ran", got)
	}
}

func nearestWord(words []string, y [Width]float32) string {
	best := ""
	bestD := float32(math.Inf(-1))
	for _, w := range words {
		v := wordVector(w)
		d := dot(y[:], v[:])
		if d > bestD {
			bestD = d
			best = w
		}
	}
	return best
}

func rowSum(m *Model, i int) float32 {
	var s float32
	for j := 0; j <= i; j++ {
		s += m.attn[i*m.T+j]
	}
	return s
}

func TestTargetsUseFullContext(t *testing.T) {
	for _, n := range []int{2, 3, 32, 33, 34, 100, 1000} {
		for _, context := range []int{1, 2, 31, 32, 64} {
			seen := make([]int, n)
			eachTarget(n, context, func(start, end int) {
				if start < 0 || end > n || end-start < 2 || end-start > context+1 {
					t.Fatalf("n=%d context=%d bad span %d:%d", n, context, start, end)
				}
				if end-1 >= context && end-start != context+1 {
					t.Fatalf("n=%d context=%d target %d span %d:%d", n, context, end-1, start, end)
				}
				seen[end-1]++
			})
			if seen[0] != 0 {
				t.Fatalf("n=%d context=%d trained a word with no predecessor", n, context)
			}
			for i := 1; i < n; i++ {
				if seen[i] != 1 {
					t.Fatalf("n=%d context=%d word %d seen %d", n, context, i, seen[i])
				}
			}
		}
	}
}

func TestSampleNegativesAvoidsTarget(t *testing.T) {
	vecs := [][Width]float32{wordVector("a"), wordVector("b"), wordVector("c")}
	rng := rand.New(rand.NewSource(1))
	dst := make([][Width]float32, 20)
	fillNeg(rng, vecs, 1, nil, dst, nil)
	ban := vecs[1]
	for i := range dst {
		if dst[i] == ban {
			t.Fatal("sampled the positive vector")
		}
	}
}

func TestFrequentNegatives(t *testing.T) {
	vecs := [][Width]float32{wordVector("the"), wordVector("and"), wordVector("cat"), wordVector("sat")}
	rng := rand.New(rand.NewSource(1))
	dst := make([][Width]float32, 4)
	fillNeg(rng, vecs, 3, []int{0, 1, 2}, dst, nil)
	if dst[0] != vecs[0] || dst[1] != vecs[1] {
		t.Fatal("frequent negatives were not placed first")
	}
	for _, v := range dst {
		if v == vecs[3] {
			t.Fatal("sampled the target")
		}
	}
	fillNeg(rng, vecs, 0, []int{0, 1}, dst, nil)
	if dst[0] != vecs[1] {
		t.Fatal("banned frequent word was used")
	}
	for _, v := range dst {
		if v == vecs[0] {
			t.Fatal("sampled the target")
		}
	}
}

func TestSample(t *testing.T) {
	var a, b, c [Width]float32
	a[0] = 1
	b[0] = 0.5
	b[1] = float32(math.Sqrt(0.75))
	c[2] = 1
	corp := &Corpus{
		Vocab:  []string{"a", "b", "c"},
		Vector: [][Width]float32{a, b, c},
	}
	if got := corp.Sample(a, rand.New(rand.NewSource(1)), 2, 0); got != "a" {
		t.Fatalf("greedy got %s", got)
	}
	rng := rand.New(rand.NewSource(1))
	seen := map[string]int{}
	for range 80 {
		seen[corp.Sample(a, rng, 2, 1)]++
	}
	if seen["c"] != 0 {
		t.Fatal("sampled outside the top two")
	}
	if seen["a"] == 0 || seen["b"] == 0 {
		t.Fatalf("samples stayed on one word: %v", seen)
	}
}

func TestWordTableStaysOnSphere(t *testing.T) {
	init := [][Width]float32{wordVector("the"), wordVector("and")}
	v := append([][Width]float32(nil), init...)
	w := NewWordTable(v)
	if w.Parameters() != 2*Width {
		t.Fatalf("parameters %d", w.Parameters())
	}
	var g [Width]float32
	g[0] = 1
	w.Add(0, g)
	w.Update(0.1)
	var ss float64
	for _, x := range w.V[0] {
		ss += float64(x) * float64(x)
	}
	if math.Abs(ss-1) > 1e-5 {
		t.Fatalf("norm^2 %v", ss)
	}
	if w.V[0] == init[0] {
		t.Fatal("vector did not move")
	}
	if w.V[1] != init[1] {
		t.Fatal("untouched vector changed")
	}
}
