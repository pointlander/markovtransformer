// Copyright 2026 The Markov Transformer Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"hash/fnv"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"unicode"
)

// commonWords is how many frequent vocabulary ids are kept for negative sampling.
const commonWords = 32

// Corpus is the word sequence from a text file and the vector of each word.
// Common holds the most frequent vocabulary ids, most frequent first.
type Corpus struct {
	Vocab  []string
	Index  map[string]int
	Vector [][Width]float32
	Seq    []int32
	Common []int
}

// Load reads a Project Gutenberg text and builds 64-wide word vectors.
// Each word starts as a unit gaussian seeded by its spelling. Training moves
// those vectors and projects them back onto the unit sphere.
func Load(path string) (*Corpus, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	words := tokenize(stripGutenberg(string(b)))
	if len(words) < 2 {
		return nil, fmt.Errorf("%s: not enough words", path)
	}
	c := &Corpus{Index: make(map[string]int, len(words)/8)}
	c.Seq = make([]int32, len(words))
	count := make([]int, 0, len(words)/8)
	for i, w := range words {
		id, ok := c.Index[w]
		if !ok {
			id = len(c.Vocab)
			c.Index[w] = id
			c.Vocab = append(c.Vocab, w)
			c.Vector = append(c.Vector, wordVector(w))
			count = append(count, 1)
		} else {
			count[id]++
		}
		c.Seq[i] = int32(id)
	}
	c.Common = topIDs(count, commonWords)
	return c, nil
}

// VectorOf returns the current vector for a known word, or the fixed
// spelling encoding for a word that never appeared in the file.
func (c *Corpus) VectorOf(word string) [Width]float32 {
	if id, ok := c.Index[word]; ok {
		return c.Vector[id]
	}
	return wordVector(word)
}

// Nearest returns the vocabulary word whose vector has the highest dot
// product with y. Word vectors are unit length, so this is nearest by cosine.
func (c *Corpus) Nearest(y [Width]float32) (string, float32) {
	bestI := 0
	best := float32(math.Inf(-1))
	for i := range c.Vector {
		v := c.Vector[i]
		var d float32
		for k := 0; k < Width; k++ {
			d += y[k] * v[k]
		}
		if d > best {
			best = d
			bestI = i
		}
	}
	return c.Vocab[bestI], best
}

// Sample draws a vocabulary word from the k nearest vectors.
// Temperature scales the dots. A temperature of 0 returns the nearest word.
func (c *Corpus) Sample(y [Width]float32, rng *rand.Rand, k int, temp float32) string {
	n := len(c.Vocab)
	if n == 0 {
		return ""
	}
	if temp <= 0 || k <= 1 {
		w, _ := c.Nearest(y)
		return w
	}
	if k > n {
		k = n
	}
	idx := make([]int, k)
	score := make([]float32, k)
	filled := 0
	for i := range c.Vector {
		d := dot(y[:], c.Vector[i][:])
		if filled < k {
			idx[filled] = i
			score[filled] = d
			filled++
			continue
		}
		worst := 0
		for j := 1; j < k; j++ {
			if score[j] < score[worst] {
				worst = j
			}
		}
		if d > score[worst] {
			idx[worst] = i
			score[worst] = d
		}
	}
	max := score[0]
	for _, s := range score[1:] {
		if s > max {
			max = s
		}
	}
	wts := make([]float64, k)
	var sum float64
	for i, s := range score {
		w := math.Exp(float64((s - max) / temp))
		wts[i] = w
		sum += w
	}
	r := rng.Float64() * sum
	for i, w := range wts {
		r -= w
		if r <= 0 {
			return c.Vocab[idx[i]]
		}
	}
	return c.Vocab[idx[k-1]]
}

func stripGutenberg(s string) string {
	const start = "*** START OF THE PROJECT GUTENBERG EBOOK"
	const end = "*** END OF THE PROJECT GUTENBERG EBOOK"
	if i := strings.Index(s, start); i >= 0 {
		s = s[i:]
		if nl := strings.IndexByte(s, '\n'); nl >= 0 {
			s = s[nl+1:]
		}
	}
	if i := strings.Index(s, end); i >= 0 {
		s = s[:i]
	}
	return s
}

func tokenize(text string) []string {
	words := make([]string, 0, len(text)/6)
	var b strings.Builder
	flush := func() {
		if b.Len() == 0 {
			return
		}
		w := b.String()
		b.Reset()
		if hasLetterOrDigit(w) {
			words = append(words, w)
		}
	}
	for _, r := range text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '\'' || r == '’' {
			b.WriteRune(r)
			continue
		}
		flush()
	}
	flush()
	return words
}

func hasLetterOrDigit(w string) bool {
	for _, r := range w {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

// wordVector maps a word onto the unit sphere in R^64.
// The direction is a gaussian vector seeded by a hash of the spelling.
func wordVector(word string) [Width]float32 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(word))
	rng := rand.New(rand.NewSource(int64(h.Sum64())))
	var v [Width]float32
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	unit(&v)
	return v
}

func unit(v *[Width]float32) {
	var ss float64
	for _, x := range v {
		ss += float64(x) * float64(x)
	}
	if ss == 0 {
		v[0] = 1
		return
	}
	inv := float32(1 / math.Sqrt(ss))
	for i := range v {
		v[i] *= inv
	}
}

func topIDs(count []int, k int) []int {
	if k > len(count) {
		k = len(count)
	}
	if k < 0 {
		k = 0
	}
	idx := make([]int, len(count))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		if count[idx[i]] != count[idx[j]] {
			return count[idx[i]] > count[idx[j]]
		}
		return idx[i] < idx[j]
	})
	out := make([]int, k)
	copy(out, idx[:k])
	return out
}

// WordTable is the trainable unit-sphere embedding of each vocabulary word.
// V is the vector storage, shared with the corpus. Adam state is per word,
// and a word's moments stay put on steps that do not use it.
type WordTable struct {
	V    [][Width]float32
	g    [][Width]float32
	m    [][Width]float32
	vel  [][Width]float32
	step []uint32
	seen []bool
	used []int
}

// NewWordTable adopts v as the embedding storage. Updates rewrite v in place.
func NewWordTable(v [][Width]float32) *WordTable {
	n := len(v)
	return &WordTable{
		V:    v,
		g:    make([][Width]float32, n),
		m:    make([][Width]float32, n),
		vel:  make([][Width]float32, n),
		step: make([]uint32, n),
		seen: make([]bool, n),
		used: make([]int, 0, 64),
	}
}

// Parameters is the number of embedding weights.
func (w *WordTable) Parameters() int {
	return len(w.V) * Width
}

// ZeroGrad clears gradients of words that were used since the last call.
func (w *WordTable) ZeroGrad() {
	for _, id := range w.used {
		w.g[id] = [Width]float32{}
		w.seen[id] = false
	}
	w.used = w.used[:0]
}

// Add accumulates a word-vector gradient.
func (w *WordTable) Add(id int, g [Width]float32) {
	if id < 0 || id >= len(w.V) {
		panic("word id out of range")
	}
	if !w.seen[id] {
		w.seen[id] = true
		w.used = append(w.used, id)
	}
	for d := 0; d < Width; d++ {
		w.g[id][d] += g[d]
	}
}

// ScaleGrad multiplies the gradients of words used since the last ZeroGrad.
func (w *WordTable) ScaleGrad(s float32) {
	for _, id := range w.used {
		for d := 0; d < Width; d++ {
			w.g[id][d] *= s
		}
	}
}

// GradSS is the sum of squares of the word gradients accumulated since ZeroGrad.
func (w *WordTable) GradSS() float64 {
	var ss float64
	for _, id := range w.used {
		for _, g := range w.g[id] {
			ss += float64(g) * float64(g)
		}
	}
	return ss
}

// Update applies Adam to words that received gradient and projects each
// updated vector back onto the unit sphere.
func (w *WordTable) Update(lr float32) {
	for _, id := range w.used {
		w.step[id]++
		adam(w.V[id][:], w.g[id][:], w.m[id][:], w.vel[id][:], lr, w.step[id])
		unit(&w.V[id])
	}
}
