// Copyright 2026 The Markov Transformer Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command markovtransformer trains a one-block transformer on pg100.txt.
//
// Each word is a fixed 64-wide vector. Self-attention uses those vectors as
// query, key, and value, with no learned input projection. The feed-forward
// layer has 256 weight sets. A hash of the causal context selects the set.
// The layer's output is trained to point at the next word vector.
package main

import (
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"time"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run() error {
	epochs := flag.Int("epochs", 1, "passes over every next-word target")
	steps := flag.Int("steps", 0, "stop after this many updates; 0 uses the whole corpus")
	batch := flag.Int("batch", 8, "windows per update")
	context := flag.Int("context", 32, "context length in words")
	negN := flag.Int("neg", 16, "negative word vectors per position")
	lr := flag.Float64("lr", 1e-2, "Adam learning rate")
	clip := flag.Float64("clip", 0, "gradient norm clip; 0 disables")
	every := flag.Int("every", 50, "print the loss every n updates")
	sampleN := flag.Int("sample", 40, "words to generate after training")
	prompt := flag.String("prompt", "To be or not to be", "generation prompt")
	data := flag.String("data", "pg100.txt", "training text")
	seed := flag.Int64("seed", 1, "rng seed")
	flag.Parse()

	if *epochs < 1 || *context < 1 || *batch < 1 || *negN < 1 || *every < 1 || *steps < 0 || *sampleN < 0 {
		return fmt.Errorf("invalid flag value")
	}

	corpus, err := Load(*data)
	if err != nil {
		return err
	}
	if len(corpus.Seq) <= *context {
		return fmt.Errorf("corpus has %d words, shorter than the context", len(corpus.Seq))
	}
	if len(corpus.Vocab) < 2 {
		return fmt.Errorf("need at least two distinct words")
	}

	model := NewModel(*seed)
	windows := 0
	eachSpan(len(corpus.Seq), *context, func(int, int) { windows++ })
	fmt.Printf("words %d  vocab %d  parameters %d\n", len(corpus.Seq), len(corpus.Vocab), model.Parameters())
	fmt.Printf("width %d  hidden %d  experts %d  context %d  windows %d\n", Width, Hidden, Experts, *context, windows)

	rng := rand.New(rand.NewSource(*seed + 1))
	vecs := make([][Width]float32, *context+1)
	words := make([]string, *context)
	expert := make([]byte, *context)
	neg := make([][][Width]float32, *context)
	for i := range neg {
		neg[i] = make([][Width]float32, *negN)
	}
	started := time.Now()
	step := 0
	done := false

	for epoch := 0; epoch < *epochs && !done; epoch++ {
		model.ZeroGrad()
		var loss float32
		var inBatch int
		var lastY [Width]float32
		var lastIn, lastTarget int
		flush := func(force bool) error {
			if inBatch == 0 {
				return nil
			}
			loss /= float32(inBatch)
			if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
				return fmt.Errorf("loss became %v at step %d", loss, step)
			}
			model.ScaleGrad(1 / float32(inBatch))
			model.Update(float32(*lr), float32(*clip))
			if force || step%*every == 0 {
				guess, score := corpus.Nearest(lastY)
				fmt.Printf("epoch %d  step %4d  loss %.4f  %s -> %s (true %s, dot %.3f)  %s\n",
					epoch+1, step, loss, corpus.Vocab[lastIn], guess, corpus.Vocab[lastTarget], score,
					time.Since(started).Round(100*time.Millisecond))
			}
			step++
			if *steps > 0 && step >= *steps {
				done = true
			}
			model.ZeroGrad()
			loss = 0
			inBatch = 0
			return nil
		}
		lastStart := (len(corpus.Seq) - 2) / *context * *context
		var spanErr error
		eachSpan(len(corpus.Seq), *context, func(start, end int) {
			if done || spanErr != nil {
				return
			}
			n := end - start
			for i := 0; i < n; i++ {
				vecs[i] = corpus.Vector[corpus.Seq[start+i]]
			}
			for i := 0; i < n-1; i++ {
				words[i] = corpus.Vocab[corpus.Seq[start+i]]
				fillNeg(rng, corpus.Vector, int(corpus.Seq[start+i+1]), neg[i])
			}
			fillExperts(words[:n-1], expert[:n-1])
			loss += model.Accumulate(vecs[:n], expert[:n-1], neg[:n-1], 1)
			copy(lastY[:], model.y)
			lastIn = int(corpus.Seq[end-2])
			lastTarget = int(corpus.Seq[end-1])
			inBatch++
			if inBatch == *batch || start == lastStart {
				spanErr = flush(start == lastStart)
			}
		})
		if spanErr != nil {
			return spanErr
		}
		if err := flush(true); err != nil {
			return err
		}
	}

	fmt.Println()
	fmt.Println(generate(model, corpus, *prompt, *context, *sampleN))
	return nil
}

// eachSpan walks the corpus in order. Each next-word target is owned by
// exactly one span. A span holds at most context+1 words.
func eachSpan(n, context int, fn func(start, end int)) {
	for start := 0; start+1 < n; start += context {
		end := start + context + 1
		if end > n {
			end = n
		}
		fn(start, end)
	}
}

func fillNeg(rng *rand.Rand, vecs [][Width]float32, ban int, dst [][Width]float32) {
	n := len(vecs)
	for i := range dst {
		id := ban
		for id == ban {
			id = rng.Intn(n)
		}
		dst[i] = vecs[id]
	}
}

func generate(m *Model, c *Corpus, prompt string, context, n int) string {
	words := tokenize(prompt)
	if len(words) == 0 {
		words = []string{"The"}
	}
	for range n {
		lo := 0
		if len(words) > context {
			lo = len(words) - context
		}
		ctx := words[lo:]
		vecs := make([][Width]float32, len(ctx))
		expert := make([]byte, len(ctx))
		for i, w := range ctx {
			vecs[i] = c.VectorOf(w)
		}
		fillExperts(ctx, expert)
		next, _ := c.Nearest(m.Predict(vecs, expert))
		words = append(words, next)
	}
	return strings.Join(words, " ")
}
