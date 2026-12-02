"""Graph construction and model shared by the supplied LLM-DDA adaptations."""

import copy
import pickle

import dgl
import dgl.nn as dglnn
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch import nn


def calc_pairwise_cosine_similarity(feat):
    feat = feat / (feat.norm(dim=1, keepdim=True) + 1e-8)
    return feat @ feat.t()


def load_dataset(args):
    """Load the heterogeneous network of drug-disease association dataset.
    """

    dr_dr = pd.read_csv(args.data_dir / 'drug_sim.csv', header=None).values
    dr_sim = dr_dr
    for i in range(len(dr_dr)):
        sorted_idx = np.argpartition(dr_sim[i], 15)
        dr_dr[i, sorted_idx[-15:]] = 1
    dr_dr = pd.DataFrame(np.array(np.where(dr_dr == 1)).T, columns=['Drug1', 'Drug2'])
    di_di = pd.read_csv(args.data_dir / 'dis_sim.csv', header=None).values
    di_sim = di_di
    for i in range(len(di_di)):
        sorted_idx = np.argpartition(di_sim[i], 15)
        di_di[i, sorted_idx[-15:]] = 1
    di_di = pd.DataFrame(np.array(np.where(di_di == 1)).T, columns=['Disease1', 'Disease2'])
    dr_di = pd.read_csv(args.data_dir / 'drug_dis.csv', header=None)
    dr_di = pd.DataFrame(np.array(np.where(dr_di == 1)).T, columns=['Drug', 'Disease'])
    graph_data = {
        ('drug', 'dr_dr', 'drug'): (torch.tensor(dr_dr['Drug1'].values),
                                        torch.tensor(dr_dr['Drug2'].values)),
        ('disease', 'di_di', 'disease'): (torch.tensor(di_di['Disease1'].values),
                                                    torch.tensor(di_di['Disease2'].values)),
        ('drug', 'dr_di', 'disease'): (torch.tensor(dr_di['Drug'].values),
                                              torch.tensor(dr_di['Disease'].values)),
        ('disease', 'di_dr', 'drug'): (torch.tensor(dr_di['Disease'].values),
                                              torch.tensor(dr_di['Drug'].values)),
    }
    g = dgl.heterograph(graph_data)
    dr_feat = np.hstack((dr_sim, np.zeros((g.num_nodes('drug'), g.num_nodes('disease')))))
    di_feat = np.hstack((np.zeros((g.num_nodes('disease'), g.num_nodes('drug'))), di_sim))
    g.nodes['drug'].data['h'] = torch.from_numpy(dr_feat).to(torch.float32)
    g.nodes['disease'].data['h'] = torch.from_numpy(di_feat).to(torch.float32)

    if args.Hybrid:
      g_llm = {}
      for num in range(args.Hybrid_num):
        with open(args.embedding_files[num][0], 'rb') as f:
            dr_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
        with open(args.embedding_files[num][1], 'rb') as f:
            di_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
        dr_sim = calc_pairwise_cosine_similarity(dr_feat)
        disease_sim = calc_pairwise_cosine_similarity(di_feat)
        dr_dr, di_di = dr_sim, disease_sim
        for i in range(len(dr_sim)):
            sorted_idx = np.argpartition(dr_sim[i], 15)
            dr_dr[i, sorted_idx[-15:]] = 1
        for i in range(len(disease_sim)):
            sorted_idx = np.argpartition(disease_sim[i], 15)
            di_di[i, sorted_idx[-15:]] = 1
        dr_dr = pd.DataFrame(np.array(np.where(dr_dr == 1)).T, columns=['Drug1', 'Drug2'])
        di_di = pd.DataFrame(np.array(np.where(di_di == 1)).T, columns=['Disease1', 'Disease2'])
        graph_data = {
            ('drug', 'dr_dr', 'drug'): (torch.tensor(dr_dr['Drug1'].values),
                                            torch.tensor(dr_dr['Drug2'].values)),
            ('disease', 'di_di', 'disease'): (torch.tensor(di_di['Disease1'].values),
                                                        torch.tensor(di_di['Disease2'].values)),
            ('drug', 'dr_di', 'disease'): (torch.tensor(dr_di['Drug'].values),
                                                  torch.tensor(dr_di['Disease'].values)),
            ('disease', 'di_dr', 'drug'): (torch.tensor(dr_di['Disease'].values),
                                                  torch.tensor(dr_di['Drug'].values)),
        }
        g_llm_temp = dgl.heterograph(graph_data)
        dr_feat = np.hstack((dr_sim, np.zeros((g_llm_temp.num_nodes('drug'), g_llm_temp.num_nodes('disease')))))
        di_feat = np.hstack((np.zeros((g_llm_temp.num_nodes('disease'), g_llm_temp.num_nodes('drug'))), disease_sim))
        g_llm_temp.nodes['drug'].data['h'] = torch.from_numpy(dr_feat).to(torch.float32)
        g_llm_temp.nodes['disease'].data['h'] = torch.from_numpy(di_feat).to(torch.float32)
        g_llm[num] = g_llm_temp
      return g, g_llm

    else:
      if args.BERT_emb:
          with open(args.embedding_files[0][0], 'rb') as f:
              dr_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
          with open(args.embedding_files[0][1], 'rb') as f:
              di_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
      if args.LLM_emb:
          with open(args.embedding_files[0][0], 'rb') as f:
              dr_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
          with open(args.embedding_files[0][1], 'rb') as f:
              di_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
      if args.LLM_new_emb:
          with open(args.embedding_files[0][0], 'rb') as f:
              dr_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
          with open(args.embedding_files[0][1], 'rb') as f:
              di_feat = torch.tensor(list(pickle.load(f).values())).to(torch.float32)
      dr_sim = calc_pairwise_cosine_similarity(dr_feat)
      disease_sim = calc_pairwise_cosine_similarity(di_feat)
      dr_dr, di_di = dr_sim, disease_sim
      for i in range(len(dr_sim)):
          sorted_idx = np.argpartition(dr_sim[i], 15)
          dr_dr[i, sorted_idx[-15:]] = 1
      for i in range(len(disease_sim)):
          sorted_idx = np.argpartition(disease_sim[i], 15)
          di_di[i, sorted_idx[-15:]] = 1
      dr_dr = pd.DataFrame(np.array(np.where(dr_dr == 1)).T, columns=['Drug1', 'Drug2'])
      di_di = pd.DataFrame(np.array(np.where(di_di == 1)).T, columns=['Disease1', 'Disease2'])
      graph_data = {
          ('drug', 'dr_dr', 'drug'): (torch.tensor(dr_dr['Drug1'].values),
                                          torch.tensor(dr_dr['Drug2'].values)),
          ('disease', 'di_di', 'disease'): (torch.tensor(di_di['Disease1'].values),
                                                      torch.tensor(di_di['Disease2'].values)),
          ('drug', 'dr_di', 'disease'): (torch.tensor(dr_di['Drug'].values),
                                                torch.tensor(dr_di['Disease'].values)),
          ('disease', 'di_dr', 'drug'): (torch.tensor(dr_di['Disease'].values),
                                                torch.tensor(dr_di['Drug'].values)),
      }
      g_llm = dgl.heterograph(graph_data)
      dr_feat = np.hstack((dr_sim, np.zeros((g_llm.num_nodes('drug'), g_llm.num_nodes('disease')))))
      di_feat = np.hstack((np.zeros((g_llm.num_nodes('disease'), g_llm.num_nodes('drug'))), disease_sim))
      g_llm.nodes['drug'].data['h'] = torch.from_numpy(dr_feat).to(torch.float32)
      g_llm.nodes['disease'].data['h'] = torch.from_numpy(di_feat).to(torch.float32)
      return g, g_llm


def remove_graph(g, test_id):
    """Delete the drug-disease associations which belong to test set
    from heterogeneous network.
    """

    test_drug_id = test_id[:, 0]
    test_dis_id = test_id[:, 1]
    edges_id = g.edge_ids(torch.tensor(test_drug_id),
                          torch.tensor(test_dis_id),
                          etype=('drug', 'dr_di', 'disease'))
    g = dgl.remove_edges(g, edges_id, etype=('drug', 'dr_di', 'disease'))
    edges_id = g.edge_ids(torch.tensor(test_dis_id),
                          torch.tensor(test_drug_id),
                          etype=('disease', 'di_dr', 'drug'))
    g = dgl.remove_edges(g, edges_id, etype=('disease', 'di_dr', 'drug'))
    return g


def generate_feat(args, g, g_llm=None):
    """Generate the node features for the heterogeneous network.
    """
    # convert protein-disease pairs to disease-protein association matrix
    # BERT feature dimension: 768; LLM feature dimension: 1536
    if isinstance(g, list):
        g_llm = g[1]
        g = g[0]
    if args.dr_fingerprint:
        drug = pd.read_csv(args.data_dir / 'drug.csv')
        mol = [Chem.MolFromSmiles(smile) for smile in drug['SMILES'].values]
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mol]
        g.nodes['drug'].data['fingerprint'] = torch.tensor(fps).to(torch.float32).to(args.device)
        dr_feat = torch.cat([g.nodes['drug'].data['h'], g.nodes['drug'].data['fingerprint']], dim=1)
    else:
        dr_feat = g.nodes['drug'].data['h']
    if args.dis_prot_assoc and args.dataset == 'Bdataset':
        # protein-disease association matrix
        disaese = pd.read_csv(args.data_dir / 'disease.csv')
        dis_prot = pd.read_csv(args.data_dir / 'protein_disease.csv')
        num_prot = dis_prot['Protein'].max()
        num_dis = dis_prot['Disease'].max()
        dis_prot_matrix = np.zeros((num_dis+1, num_prot+1))
        dis_prot_matrix[dis_prot['Disease'], dis_prot['Protein']] = 1
        g.nodes['disease'].data['dis_prot_assoc'] = torch.from_numpy(dis_prot_matrix).to(torch.float32).to(args.device)
        dis_feat = torch.cat([g.nodes['disease'].data['h'], g.nodes['disease'].data['dis_prot_assoc']], dim=1)
    else:
        dis_feat = g.nodes['disease'].data['h']

    if args.Hybrid:
      drug_LLM_emb = {}
      disease_LLM_emb = {}
      for num in range(args.Hybrid_num):
        drug_LLM_emb[num] = g_llm[num].nodes['drug'].data['h']
        disease_LLM_emb[num] = g_llm[num].nodes['disease'].data['h']
      if args.concatenate_type == 'as_node':
        if args.hybrid_as_node_process_type == "mean":
          drug_LLM_emb = list(drug_LLM_emb.values()).mean(dim=0)
          disease_LLM_emb = list(disease_LLM_emb.values()).mean(dim=0)
        elif args.hybrid_as_node_process_type == "concat":
          drug_LLM_emb = list(drug_LLM_emb.values()).permute(1, 0, 2).reshape(drug_LLM_emb.size(1), -1)
          disease_LLM_emb = list(disease_LLM_emb.values()).permute(1, 0, 2).reshape(disease_LLM_emb.size(1), -1)

    else:
      if args.BERT_emb or args.LLM_emb or args.LLM_new_emb:
          drug_LLM_emb = g_llm.nodes['drug'].data['h']
          disease_LLM_emb = g_llm.nodes['disease'].data['h']

    if args.concatenate_type == 'as_node':
        return {'drug': torch.cat([dr_feat, drug_LLM_emb], dim=1),
                'disease': torch.cat([dis_feat, disease_LLM_emb], dim=1)}
    elif args.concatenate_type == 'none':
        return {'drug': dr_feat, 'disease': dis_feat}
    else:
        if args.Hybrid:
          np.save(args.feature_dir / 'drug_sim_feat.npy', dr_feat.cpu().numpy())
          np.save(args.feature_dir / 'disease_sim_feat.npy', dis_feat.cpu().numpy())
          for num in range(args.Hybrid_num):
            np.save(args.feature_dir / f'drug_LLM_emb_{num}.npy', drug_LLM_emb[num].cpu().numpy())
            np.save(args.feature_dir / f'disease_LLM_emb_{num}.npy', disease_LLM_emb[num].cpu().numpy())
          return {'drug': dr_feat, 'disease': dis_feat,
                  'drug_LLM': drug_LLM_emb, 'disease_LLM': disease_LLM_emb}
        else:
          np.save(args.feature_dir / 'drug_sim_feat.npy', dr_feat.cpu().numpy())
          np.save(args.feature_dir / 'disease_sim_feat.npy', dis_feat.cpu().numpy())
          np.save(args.feature_dir / 'drug_LLM_emb.npy', drug_LLM_emb.cpu().numpy())
          np.save(args.feature_dir / 'disease_LLM_emb.npy', disease_LLM_emb.cpu().numpy())
          return {'drug': dr_feat, 'disease': dis_feat,
                  'drug_LLM': drug_LLM_emb, 'disease_LLM': disease_LLM_emb}


class InnerProductDecoder(nn.Module):
    """Decoder model layer for link prediction."""

    def __init__(self, input_dim=None, dropout=0.4):
        super(InnerProductDecoder, self).__init__()
        self.dropout = nn.Dropout(dropout)
        if input_dim:
            self.weights_D = nn.Linear(input_dim, input_dim, bias=False)
            nn.init.xavier_uniform_(self.weights_D.weight)
            self.weights_R = nn.Linear(input_dim, input_dim, bias=False)
            nn.init.xavier_uniform_(self.weights_R.weight)

    def forward(self, feature):
        feature['drug'] = self.dropout(feature['drug'])
        feature['disease'] = self.dropout(feature['disease'])
        R = feature['drug']
        D = feature['disease']
        R = self.weights_R(R)
        D = self.weights_D(D)
        outputs = R @ D.T
        return outputs


class Node_Encoder(nn.Module):
    """The base HeteroGCN layer."""

    def __init__(self, in_feats, out_feats, dropout, rel_names):
        super().__init__()
        HeteroGraphdict = {}
        for rel in rel_names:
            graphconv = dglnn.GraphConv(in_feats, out_feats)
            nn.init.xavier_normal_(graphconv.weight)
            HeteroGraphdict[rel] = graphconv
        self.dropout = nn.Dropout(p=dropout)
        self.embedding = dglnn.HeteroGraphConv(HeteroGraphdict, aggregate='sum')
        self.bn_layer = nn.BatchNorm1d(out_feats)
        self.prelu = nn.PReLU()

    def forward(self, graph, inputs, bn=False, dp=False):
        h = self.embedding(graph, inputs)
        if bn and dp:
            h = {k: self.prelu(self.dropout(self.bn_layer(v))) for k, v in h.items()}
        elif dp:
            h = {k: self.prelu(self.dropout(v)) for k, v in h.items()}
        elif bn:
            h = {k: self.prelu(self.bn_layer(v)) for k, v in h.items()}
        else:
            h = {k: self.prelu(v) for k, v in h.items()}
        return h


class SemanticAttention(nn.Module):
    """The base attention mechanism used in
    topological subnet embedding block and layer attention block.
    """

    def __init__(self, in_feats, hidden_size=128):
        super(SemanticAttention, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_feats, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z, is_print=False):
        w = self.project(z).mean(0)
        beta = torch.softmax(w, dim=0)
        beta = beta.expand((z.shape[0],) + beta.shape)
        if is_print:
            print(beta)
        return (beta * z).sum(1)


class Model(nn.Module):
    """The overall MODDA architecture."""

    def __init__(self, args, etypes, ntypes, in_feats):
        super(Model, self).__init__()
        self.ntypes = ntypes
        self.model_type = args.concatenate_type
        self.hybrid = args.Hybrid
        if args.Hybrid:
          self.hybrid_num = args.Hybrid_num
        hidden_feats = args.hidden_feats
        dropout = args.dropout

        self.drug_linear = nn.Linear(in_feats[0], hidden_feats)
        nn.init.xavier_normal_(self.drug_linear.weight)
        self.disease_linear = nn.Linear(in_feats[1], hidden_feats)
        nn.init.xavier_normal_(self.disease_linear.weight)
        self.encoder_1 = Node_Encoder(hidden_feats, hidden_feats, dropout, etypes)
        self.encoder_2 = Node_Encoder(hidden_feats, hidden_feats, dropout, etypes)

        if self.model_type == 'graph_ae':
          if args.Hybrid:
            self.drug_linear_LLM = {}
            self.disease_linear_LLM = {}
            self.encoder_LLM_1 = {}
            self.encoder_LLM_2 = {}
            for num in range(args.Hybrid_num):
              self.drug_linear_LLM[num] = nn.Linear(in_feats[2][num].shape[1], hidden_feats)
              nn.init.xavier_normal_(self.drug_linear_LLM[num].weight)
              self.disease_linear_LLM[num] = nn.Linear(in_feats[3][num].shape[1], hidden_feats)
              nn.init.xavier_normal_(self.disease_linear_LLM[num].weight)
              self.encoder_LLM_1[num] = nn.Linear(hidden_feats, hidden_feats)
              nn.init.xavier_normal_(self.encoder_LLM_1[num].weight)
              self.encoder_LLM_2[num] = nn.Linear(hidden_feats, hidden_feats)
              nn.init.xavier_normal_(self.encoder_LLM_2[num].weight)
          else:
            self.drug_linear_LLM = nn.Linear(in_feats[2], hidden_feats)
            nn.init.xavier_normal_(self.drug_linear_LLM.weight)
            self.disease_linear_LLM = nn.Linear(in_feats[3], hidden_feats)
            nn.init.xavier_normal_(self.disease_linear_LLM.weight)
            self.encoder_LLM_1 = nn.Linear(hidden_feats, hidden_feats)
            nn.init.xavier_normal_(self.encoder_LLM_1.weight)
            self.encoder_LLM_2 = nn.Linear(hidden_feats, hidden_feats)
            nn.init.xavier_normal_(self.encoder_LLM_2.weight)

        if self.model_type in ['graph_graph', 'cross_graph']:
          if args.Hybrid:
            self.drug_linear_LLM = {}
            self.disease_linear_LLM = {}
            self.encoder_LLM_1 = {}
            self.encoder_LLM_2 = {}
            for num in range(args.Hybrid_num):
              self.drug_linear_LLM[num] = nn.Linear(in_feats[2][num].shape[1], hidden_feats)
              nn.init.xavier_normal_(self.drug_linear_LLM[num].weight)
              self.disease_linear_LLM[num] = nn.Linear(in_feats[3][num].shape[1], hidden_feats)
              nn.init.xavier_normal_(self.disease_linear_LLM[num].weight)
              self.encoder_LLM_1[num] = Node_Encoder(hidden_feats, hidden_feats, dropout, etypes)
              self.encoder_LLM_2[num] = Node_Encoder(hidden_feats, hidden_feats, dropout, etypes)
          else:
            self.drug_linear_LLM = nn.Linear(in_feats[2], hidden_feats)
            nn.init.xavier_normal_(self.drug_linear_LLM.weight)
            self.disease_linear_LLM = nn.Linear(in_feats[3], hidden_feats)
            nn.init.xavier_normal_(self.disease_linear_LLM.weight)
            self.encoder_LLM_1 = Node_Encoder(hidden_feats, hidden_feats, dropout, etypes)
            self.encoder_LLM_2 = Node_Encoder(hidden_feats, hidden_feats, dropout, etypes)

        self.layer_attention_layer_drug = SemanticAttention(hidden_feats)
        self.layer_attention_layer_dis = SemanticAttention(hidden_feats)

        self.layer_attention_layer_dis_LLM = SemanticAttention(hidden_feats)
        self.layer_attention_layer_drug_LLM = SemanticAttention(hidden_feats)

        self.predict = InnerProductDecoder(hidden_feats)

    def forward(self, g, x):
        if isinstance(g, list):
            g_llm = g[1]
            g = g[0]
        dr_emb, di_emb = [], []
        if self.hybrid:
          dr_LLM_emb, di_LLM_emb = {k: [] for k in range(self.hybrid_num)}, {k: [] for k in range(self.hybrid_num)}
        else:
          dr_LLM_emb, di_LLM_emb = [], []
        if self.model_type in ['none', 'as_node']:
            h = {'drug': x['drug'], 'disease': x['disease']}
        else:
            h = {'drug': x['drug'], 'disease': x['disease']}
            h_llm = {'drug': copy.deepcopy(x['drug_LLM']), 'disease': copy.deepcopy(x['disease_LLM'])}
        for ntype in self.ntypes:
            h[ntype] = x[ntype]
        h['drug'] = self.drug_linear(h['drug'])
        h['disease'] = self.disease_linear(h['disease'])
        dr_emb.append(h['drug'])
        di_emb.append(h['disease'])

        h = self.encoder_1(g, h, bn=True, dp=True)
        dr_emb.append(h['drug'])
        di_emb.append(h['disease'])
        h = self.encoder_2(g, h, bn=True, dp=True)
        dr_emb.append(h['drug'])
        di_emb.append(h['disease'])

        if self.hybrid:
          for num in range(self.hybrid_num):
            if self.model_type in ['graph_graph', 'cross_graph']:
                h_llm['drug'][num] = self.drug_linear_LLM[num](h_llm['drug'][num])
                h_llm['disease'][num] = self.disease_linear_LLM[num](h_llm['disease'][num])

                dr_LLM_emb[num].append(h_llm['drug'][num])
                di_LLM_emb[num].append(h_llm['disease'][num])

                h_llm_temp = {}
                h_llm_temp['drug'] = h_llm['drug'][num]
                h_llm_temp['disease'] = h_llm['disease'][num]

                h_llm_temp = self.encoder_LLM_1[num](g_llm[num] if self.model_type == 'graph_graph' else g_llm[num],
                                          h_llm_temp, bn=True, dp=True)
                dr_LLM_emb[num].append(h_llm_temp['drug'])
                di_LLM_emb[num].append(h_llm_temp['disease'])

                h_llm_temp = self.encoder_LLM_2[num](g_llm[num] if self.model_type == 'graph_graph' else g_llm[num],
                                          h_llm_temp, bn=True, dp=True)
                dr_LLM_emb[num].append(h_llm_temp['drug'])
                di_LLM_emb[num].append(h_llm_temp['disease'])

                h_llm['drug'][num] = h_llm_temp['drug']
                h_llm['disease'][num] = h_llm_temp['disease']

                if self.model_type == 'cross_graph':
                    h['drug'], h_llm['drug'][num] = dr_emb[0], dr_LLM_emb[0]
                    h['disease'], h_llm['disease'][num] = di_emb[0], di_LLM_emb[0]
                    h = self.encoder_1(g_llm[num], h, bn=True, dp=True)
                    dr_emb.append(h['drug'])
                    di_emb.append(h['disease'])
                    h = self.encoder_2(g_llm[num], h, bn=True, dp=True)
                    dr_emb.append(h['drug'])
                    di_emb.append(h['disease'])

                    h_llm_temp = {}
                    h_llm_temp['drug'] = h_llm['drug'][num]
                    h_llm_temp['disease'] = h_llm['disease'][num]

                    h_llm_temp = self.encoder_LLM_1[num](g, h_llm_temp, bn=True, dp=True)
                    dr_LLM_emb[num].append(h_llm_temp['drug'])
                    di_LLM_emb[num].append(h_llm_temp['disease'])
                    h_llm_temp = self.encoder_LLM_2[num](g, h_llm_temp, bn=True, dp=True)
                    dr_LLM_emb[num].append(h_llm_temp['drug'])
                    di_LLM_emb[num].append(h_llm_temp['disease'])

                    h_llm['drug'][num] = h_llm_temp['drug']
                    h_llm['disease'][num] = h_llm_temp['disease']

            elif self.model_type == 'graph_ae':
                h_llm['drug'][num] = self.drug_linear_LLM[num](h_llm['drug'][num])
                h_llm['disease'][num] = self.disease_linear_LLM[num](h_llm['disease'][num])
                dr_LLM_emb[num].append(h_llm['drug'][num])
                di_LLM_emb[num].append(h_llm['disease'][num])
                h_llm['drug'][num] = self.encoder_LLM_1[num](h_llm['drug'][num])
                h_llm['disease'][num] = self.encoder_LLM_1[num](h_llm['disease'][num])
                dr_LLM_emb[num].append(h_llm['drug'][num])
                di_LLM_emb[num].append(h_llm['disease'][num])
                h_llm['drug'][num] = self.encoder_LLM_2[num](h_llm['drug'][num])
                h_llm['disease'][num] = self.encoder_LLM_2[num](h_llm['disease'][num])
                dr_LLM_emb[num].append(h_llm['drug'][num])
                di_LLM_emb[num].append(h_llm['disease'][num])

          drug_emb_list = dr_emb + sum(dr_LLM_emb.values(), [])
          dis_emb_list = di_emb + sum(di_LLM_emb.values(), [])

        else:
          if self.model_type in ['graph_graph', 'cross_graph']:
              h_llm['drug'] = self.drug_linear_LLM(h_llm['drug'])
              h_llm['disease'] = self.disease_linear_LLM(h_llm['disease'])
              dr_LLM_emb.append(h_llm['drug'])
              di_LLM_emb.append(h_llm['disease'])
              h_llm = self.encoder_LLM_1(g_llm if self.model_type == 'graph_graph' else g_llm,
                                        h_llm, bn=True, dp=True)
              dr_LLM_emb.append(h_llm['drug'])
              di_LLM_emb.append(h_llm['disease'])
              h_llm = self.encoder_LLM_2(g_llm if self.model_type == 'graph_graph' else g_llm,
                                        h_llm, bn=True, dp=True)
              dr_LLM_emb.append(h_llm['drug'])
              di_LLM_emb.append(h_llm['disease'])

              if self.model_type == 'cross_graph':
                  h['drug'], h_llm['drug'] = dr_emb[0], dr_LLM_emb[0]
                  h['disease'], h_llm['disease'] = di_emb[0], di_LLM_emb[0]
                  h = self.encoder_1(g_llm, h, bn=True, dp=True)
                  dr_emb.append(h['drug'])
                  di_emb.append(h['disease'])
                  h = self.encoder_2(g_llm, h, bn=True, dp=True)
                  dr_emb.append(h['drug'])
                  di_emb.append(h['disease'])

                  h_llm = self.encoder_LLM_1(g, h_llm, bn=True, dp=True)
                  dr_LLM_emb.append(h_llm['drug'])
                  di_LLM_emb.append(h_llm['disease'])
                  h_llm = self.encoder_LLM_2(g, h_llm, bn=True, dp=True)
                  dr_LLM_emb.append(h_llm['drug'])
                  di_LLM_emb.append(h_llm['disease'])

          elif self.model_type == 'graph_ae':
              h_llm['drug'] = self.drug_linear_LLM(h_llm['drug'])
              h_llm['disease'] = self.disease_linear_LLM(h_llm['disease'])
              dr_LLM_emb.append(h_llm['drug'])
              di_LLM_emb.append(h_llm['disease'])
              h_llm['drug'] = self.encoder_LLM_1(h_llm['drug'])
              h_llm['disease'] = self.encoder_LLM_1(h_llm['disease'])
              dr_LLM_emb.append(h_llm['drug'])
              di_LLM_emb.append(h_llm['disease'])
              h_llm['drug'] = self.encoder_LLM_2(h_llm['drug'])
              h_llm['disease'] = self.encoder_LLM_2(h_llm['disease'])
              dr_LLM_emb.append(h_llm['drug'])
              di_LLM_emb.append(h_llm['disease'])

          drug_emb_list = dr_emb + dr_LLM_emb
          dis_emb_list = di_emb + di_LLM_emb

        if self.model_type != 'none':
            ### Attention Layer by stacking Node and LLM
            h['drug'] = self.layer_attention_layer_drug(torch.stack(drug_emb_list, dim=1))
            h['disease'] = self.layer_attention_layer_dis(torch.stack(dis_emb_list, dim=1))

            # ### No Attention Layer. Aggregate by Mean
            # drug_tensor = torch.stack(drug_emb_list, dim=1)  # shape [N, L, H]
            # dis_tensor  = torch.stack(dis_emb_list,  dim=1)
            # h['drug']    = drug_tensor.mean(dim=1)          # now [N, H]
            # h['disease'] = dis_tensor.mean(dim=1)

        return self.predict(h)
