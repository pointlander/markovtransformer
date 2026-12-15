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
	"strings"
	"unicode"
)

// Corpus is the word sequence from a text file and the fixed vector of each word.
type Corpus struct {
	Vocab  []string
	Index  map[string]int
	Vector [][Width]float32
	Seq    []int32
}

// Load reads a Project Gutenberg text and builds 64-wide word vectors.
// Vectors are a deterministic function of the word, so the same spelling
// always maps to the same point. They are inputs, not trained parameters.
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
	for i, w := range words {
		id, ok := c.Index[w]
		if !ok {
			id = len(c.Vocab)
			c.Index[w] = id
			c.Vocab = append(c.Vocab, w)
			c.Vector = append(c.Vector, wordVector(w))
		}
		c.Seq[i] = int32(id)
	}
	return c, nil
}

// VectorOf returns the corpus vector for a known word, or the same encoding
// for a word that never appeared in the file.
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
	var ss float64
	for i := range v {
		x := rng.NormFloat64()
		v[i] = float32(x)
		ss += x * x
	}
	if ss == 0 {
		v[0] = 1
		return v
	}
	inv := float32(1 / math.Sqrt(ss))
	for i := range v {
		v[i] *= inv
	}
	return v
}
