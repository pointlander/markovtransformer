// Copyright 2026 The Markov Transformer Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command markovtransformer trains a one-block transformer on pg100.txt.
//
// Each word is a 64-wide unit vector, trained with the rest of the model.
// Self-attention uses those vectors as query, key, and value, with no learned
// input projection. The state at a position is a quarter of the word vector
// plus the attention output. The feed-forward layer has 256 weight sets.
// A hash of the most recent word selects the set. Each next word is predicted
// once from a full context window, and generation samples among the nearest words.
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
	epochs := flag.Int("epochs", 2, "passes over every next-word target")
	steps := flag.Int("steps", 0, "stop after this many updates; 0 uses the whole corpus")
	batch := flag.Int("batch", 8, "windows per update")
	context := flag.Int("context", 32, "context length in words")
	negN := flag.Int("neg", 32, "negative word vectors per position")
	lr := flag.Float64("lr", 1e-2, "Adam learning rate")
	clip := flag.Float64("clip", 0, "gradient norm clip; 0 disables")
	every := flag.Int("every", 50, "print the loss every n updates")
	sampleN := flag.Int("sample", 40, "words to generate after training")
	topk := flag.Int("topk", 16, "nearest words eligible at generation")
	temp := flag.Float64("temp", 0.2, "generation temperature; 0 picks the nearest word")
	prompt := flag.String("prompt", "To be or not to be", "generation prompt")
	data := flag.String("data", "pg100.txt", "training text")
	seed := flag.Int64("seed", 1, "rng seed")
	flag.Parse()

	if *epochs < 1 || *context < 1 || *batch < 1 || *negN < 1 || *every < 1 || *steps < 0 || *sampleN < 0 || *topk < 1 || *temp < 0 {
		return fmt.Errorf("invalid flag value")
	}

	corpus, err := Load(*data)
	if err != nil {
		return err
	}
	if len(corpus.Vocab) < 2 {
		return fmt.Errorf("need at least two distinct words")
	}

	model := NewModel(*seed)
	table := NewWordTable(corpus.Vector)
	windows := 0
	eachTarget(len(corpus.Seq), *context, func(int, int) { windows++ })
	fmt.Printf("words %d  vocab %d  parameters %d\n", len(corpus.Seq), len(corpus.Vocab), model.Parameters()+table.Parameters())
	fmt.Printf("width %d  hidden %d  experts %d  context %d  windows %d\n", Width, Hidden, Experts, *context, windows)

	rng := rand.New(rand.NewSource(*seed + 1))
	vecs := make([][Width]float32, *context+1)
	words := make([]string, *context)
	expert := make([]byte, *context)
	neg := make([][][Width]float32, *context)
	dNeg := make([][][Width]float32, *context)
	for i := range neg {
		neg[i] = make([][Width]float32, *negN)
		dNeg[i] = make([][Width]float32, *negN)
	}
	negID := make([]int, *negN)
	dIn := make([][Width]float32, *context)
	dPos := make([][Width]float32, *context)
	started := time.Now()
	step := 0
	done := false

	for epoch := 0; epoch < *epochs && !done; epoch++ {
		model.ZeroGrad()
		table.ZeroGrad()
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
			printStep := force || step%*every == 0
			var guess string
			var score float32
			if printStep {
				guess, score = corpus.Nearest(lastY)
			}
			inv := float32(1) / float32(inBatch)
			model.ScaleGrad(inv)
			table.ScaleGrad(inv)
			if s := clipScale(float32(*clip), model.GradSS()+table.GradSS()); s != 1 {
				model.ScaleGrad(s)
				table.ScaleGrad(s)
			}
			model.Update(float32(*lr), 0)
			table.Update(float32(*lr))
			if printStep {
				fmt.Printf("epoch %d  step %4d  loss %.4f  %s -> %s (true %s, dot %.3f)  %s\n",
					epoch+1, step, loss, corpus.Vocab[lastIn], guess, corpus.Vocab[lastTarget], score,
					time.Since(started).Round(100*time.Millisecond))
			}
			step++
			if *steps > 0 && step >= *steps {
				done = true
			}
			model.ZeroGrad()
			table.ZeroGrad()
			loss = 0
			inBatch = 0
			return nil
		}
		nWords := len(corpus.Seq)
		var spanErr error
		eachTarget(nWords, *context, func(start, end int) {
			if done || spanErr != nil {
				return
			}
			n := end - start
			for i := 0; i < n; i++ {
				vecs[i] = corpus.Vector[corpus.Seq[start+i]]
			}
			for i := 0; i < n-1; i++ {
				words[i] = corpus.Vocab[corpus.Seq[start+i]]
			}
			fillExperts(words[:n-1], expert[:n-1])
			fillNeg(rng, corpus.Vector, int(corpus.Seq[end-1]), corpus.Common, neg[n-2], negID)
			loss += model.AccumulateEmbed(vecs[:n], expert[:n-1], neg[:n-1], 1, true, dIn, dPos, dNeg)
			for i := 0; i < n-1; i++ {
				table.Add(int(corpus.Seq[start+i]), dIn[i])
			}
			table.Add(int(corpus.Seq[end-1]), dPos[n-2])
			for j, id := range negID {
				table.Add(id, dNeg[n-2][j])
			}
			copy(lastY[:], model.y)
			lastIn = int(corpus.Seq[end-2])
			lastTarget = int(corpus.Seq[end-1])
			inBatch++
			if inBatch == *batch || end == nWords {
				spanErr = flush(end == nWords)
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
	sampleRNG := rand.New(rand.NewSource(*seed + 2))
	fmt.Println(generate(model, corpus, sampleRNG, *prompt, *context, *sampleN, *topk, float32(*temp)))
	return nil
}

// eachTarget calls fn once per next-word target. The window is [start, end),
// the predicted word is seq[end-1], and the context is the preceding words,
// capped at context. A target with at least context predecessors therefore
// sees a full window, and each target is visited once.
func eachTarget(n, context int, fn func(start, end int)) {
	for end := 2; end <= n; end++ {
		start := end - (context + 1)
		if start < 0 {
			start = 0
		}
		fn(start, end)
	}
}

// fillNeg writes negative word vectors for one target. Half of the slots are
// frequent words, so tokens such as "the" and "and" are pushed down even when
// a uniform draw would miss them. The target id is never used. ids, when
// non-nil, receives the vocabulary id of each negative.
func fillNeg(rng *rand.Rand, vecs [][Width]float32, ban int, common []int, dst [][Width]float32, ids []int) {
	if len(vecs) < 2 {
		panic("need a negative")
	}
	if ids != nil && len(ids) < len(dst) {
		panic("neg id buffer is short")
	}
	nFreq := len(dst) / 2
	if nFreq == 0 && len(common) > 0 && len(dst) > 0 {
		nFreq = 1
	}
	n := 0
	for _, id := range common {
		if n >= nFreq {
			break
		}
		if id < 0 || id >= len(vecs) || id == ban {
			continue
		}
		dst[n] = vecs[id]
		if ids != nil {
			ids[n] = id
		}
		n++
	}
	for n < len(dst) {
		id := rng.Intn(len(vecs))
		if id == ban {
			continue
		}
		dst[n] = vecs[id]
		if ids != nil {
			ids[n] = id
		}
		n++
	}
}

func generate(m *Model, c *Corpus, rng *rand.Rand, prompt string, context, n, topk int, temp float32) string {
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
		words = append(words, c.Sample(m.Predict(vecs, expert), rng, topk, temp))
	}
	return strings.Join(words, " ")
}
