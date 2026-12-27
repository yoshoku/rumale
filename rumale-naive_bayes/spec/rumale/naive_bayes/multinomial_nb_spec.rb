# frozen_string_literal: true

require 'spec_helper'

RSpec.describe Rumale::NaiveBayes::MultinomialNB do
  let(:x) { Numo::DFloat[[4, 3, 0, 0], [4, 0, 0, 0], [4, 0, 1, 0], [0, 0, 5, 3], [0, 0, 0, 3], [0, 1, 5, 3]] }
  let(:y) { Numo::Int32[1, 1, 1, -1, -1, -1] }
  let(:n_samples) { x.shape[0] }
  let(:n_features) { x.shape[1] }
  let(:classes) { y.to_a.uniq.sort }
  let(:n_classes) { classes.size }
  let(:estimator) { described_class.new(smoothing_param: 1.0).fit(x, y) }
  let(:probs) { estimator.predict_proba(x) }
  let(:score) { estimator.score(x, y) }
  let(:func_vals) { estimator.decision_function(x) }
  let(:predicted) { estimator.predict(x) }
  let(:predicted_by_probs) { Numo::Int32[*Array.new(n_samples) { |n| classes[probs[n, true].max_index] }] }

  it 'classifies two clusters data.', :aggregate_failures do
    expect(estimator.class_priors).to be_a(Numo::DFloat)
    expect(estimator.class_priors).to be_contiguous
    expect(estimator.class_priors.ndim).to eq(1)
    expect(estimator.class_priors.shape[0]).to eq(n_classes)
    expect(estimator.feature_probs).to be_a(Numo::DFloat)
    expect(estimator.feature_probs).to be_contiguous
    expect(estimator.feature_probs.ndim).to eq(2)
    expect(estimator.feature_probs.shape[0]).to eq(n_classes)
    expect(estimator.feature_probs.shape[1]).to eq(n_features)
    expect(estimator.classes).to be_a(Numo::Int32)
    expect(estimator.classes).to be_contiguous
    expect(estimator.classes.ndim).to eq(1)
    expect(estimator.classes.shape[0]).to eq(n_classes)
    expect(func_vals).to be_a(Numo::DFloat)
    expect(func_vals).to be_contiguous
    expect(func_vals.ndim).to eq(2)
    expect(func_vals.shape[0]).to eq(n_samples)
    expect(func_vals.shape[1]).to eq(n_classes)
    expect(predicted).to be_a(Numo::Int32)
    expect(predicted).to be_contiguous
    expect(predicted.ndim).to eq(1)
    expect(predicted.shape[0]).to eq(n_samples)
    expect(predicted).to eq(y)
    expect(score).to eq(1.0)
  end

  it 'estimates class probabilities with two clusters dataset.', :aggregate_failures do
    expect(probs).to be_a(Numo::DFloat)
    expect(probs).to be_contiguous
    expect(probs.ndim).to eq(2)
    expect(probs.shape[0]).to eq(n_samples)
    expect(probs.shape[1]).to eq(n_classes)
    expect(predicted_by_probs).to eq(y)
  end

  context 'when the frequencies of features differ between classes' do
    let(:x) { Numo::DFloat[[3, 1], [4, 2], [1, 3], [2, 5]] }
    let(:y) { Numo::Int32[0, 0, 1, 1] }
    let(:x_test) { Numo::DFloat[[1, 6], [6, 1], [300, 900]] }

    it 'takes the frequencies into account', :aggregate_failures do
      # feature_probs are [[8/12, 4/12], [4/13, 9/13]]
      expected = Numo::NMath.log(Numo::DFloat[[0.5, 0.5]]) +
                 x_test.dot(Numo::NMath.log(Numo::DFloat[[8.0 / 12, 4.0 / 13], [4.0 / 12, 9.0 / 13]]))
      expect((estimator.decision_function(x_test) - expected).abs.max).to be < 1e-8
      expect(estimator.predict(x_test)).to eq(Numo::Int32[1, 0, 1])
    end

    it 'estimates class probabilities of samples with large frequencies', :aggregate_failures do
      probs = estimator.predict_proba(x_test)
      expect(probs.isfinite).to be_all
      expect((probs.sum(axis: 1) - 1).abs.max).to be < 1e-8
      expect(probs[2, 1]).to be_within(1e-8).of(1)
    end
  end

  context 'with large sample sizes' do
    let(:x) { Numo::DFloat.new(1_000_000, 4).rand }
    let(:y) { Numo::Int32.new(1_000_000).rand(-1, 1) }

    it 'does not raise SystemStackError', :aggregate_failures do
      expect do
        estimator
        score
      end.not_to raise_error
    end
  end
end
