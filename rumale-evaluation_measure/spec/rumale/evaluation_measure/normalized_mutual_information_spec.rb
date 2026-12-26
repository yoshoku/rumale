# frozen_string_literal: true

require 'spec_helper'

RSpec.describe Rumale::EvaluationMeasure::NormalizedMutualInformation do
  let(:ground_truth) { Numo::Int32[1, 1, 2, 2, 3, 3, 0, 0, 4, 4] }
  let(:predicted) { Numo::Int32[0, 1, 1, 2, 0, 3, 0, 0, 4, 4] }

  it 'calculates normalized mutual information of clustering result', :aggregate_failures do
    evaluator = described_class.new
    nmi = evaluator.score(ground_truth, predicted)
    expect(nmi).to be_a(Float)
    expect(nmi).to be_within(5.0e-6).of(0.685653)
    expect(evaluator.score(Numo::Int32[1, 1, 0, 0], Numo::Int32[0, 0, 1, 1])).to eq(1.0)
    expect(evaluator.score(Numo::Int32[0, 0, 0, 0], Numo::Int32[0, 1, 2, 3])).to be_zero
  end

  it 'returns 1.0 when both labelings are a single cluster or empty', :aggregate_failures do
    evaluator = described_class.new
    expect(evaluator.score(Numo::Int32[0, 0, 0, 0], Numo::Int32[1, 1, 1, 1])).to eq(1.0)
    expect(evaluator.score(Numo::Int32[], Numo::Int32[])).to eq(1.0)
  end

  it 'returns 0.0 when only the predicted labels are a single cluster' do
    evaluator = described_class.new
    expect(evaluator.score(Numo::Int32[0, 0, 1, 1], Numo::Int32[0, 0, 0, 0])).to eq(0.0)
  end

  it 'raises ArgumentError when the numbers of labels differ', :aggregate_failures do
    evaluator = described_class.new
    expect { evaluator.score(Numo::Int32[], Numo::Int32[1, 1, 1]) }.to raise_error(ArgumentError)
    expect { evaluator.score(Numo::Int32[1, 1, 1], Numo::Int32[]) }.to raise_error(ArgumentError)
    expect { evaluator.score(Numo::Int32[0, 0, 1, 1], Numo::Int32[0, 1, 1]) }.to raise_error(ArgumentError)
  end
end
