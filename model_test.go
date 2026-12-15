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
	var left, right []string
	var el, er byte
	for i := 0; i < 64; i++ {
		left = []string{"red", "cat"}
		right = []string{"blue", "cat"}
		if i > 0 {
			left = []string{"red", string(rune('a' + i))}
			right = []string{"blue", string(rune('a' + i))}
		}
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
		t.Fatal("earlier word did not change the expert")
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

	const steps = 200
	lr := float32(0.05)
	var first, last float32
	for step := 0; step < steps; step++ {
		m.ZeroGrad()
		loss := m.Accumulate(v1, f1, n1, 0.5)
		loss += m.Accumulate(v2, f2, n2, 0.5)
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
	if got := nearestWord(words, m.Predict(v1[:2], f1)); got != "sat" {
		t.Fatalf("red cat -> %s, want sat", got)
	}
	if got := nearestWord(words, m.Predict(v2[:2], f2)); got != "ran" {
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

func TestSpansCoverEveryTarget(t *testing.T) {
	for _, n := range []int{2, 3, 32, 33, 34, 100, 1000} {
		for _, context := range []int{1, 2, 31, 32, 64} {
			seen := make([]int, n)
			eachSpan(n, context, func(start, end int) {
				if start < 0 || end > n || end-start < 2 || end-start > context+1 {
					t.Fatalf("n=%d context=%d bad span %d:%d", n, context, start, end)
				}
				for i := start + 1; i < end; i++ {
					seen[i]++
				}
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
	fillNeg(rng, vecs, 1, dst)
	ban := vecs[1]
	for i := range dst {
		if dst[i] == ban {
			t.Fatal("sampled the positive vector")
		}
	}
}
