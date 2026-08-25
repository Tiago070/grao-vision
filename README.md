# GrãoVision

Classificador automático de grãos de soja usando YOLO11n-cls.

## Problema

A classificação de grãos de soja costuma depender de inspeção visual manual, um processo sujeito à fadiga, à subjetividade e a variações entre operadores. O GrãoVision busca automatizar essa etapa, classificando cada imagem em uma categoria de qualidade.

## Dataset

O projeto usa o **Soybean Image Dataset**, de Lin et al. (2023), publicado no Mendeley Data e identificado pelo DOI [10.1016/j.dib.2023.109300](https://doi.org/10.1016/j.dib.2023.109300).

O notebook registra 5.513 imagens, distribuídas nas classes:

- `broken` (quebrado): 1.002 imagens
- `immature` (imaturo): 1.125 imagens
- `intact` (intacto): 1.201 imagens
- `skin_damaged` (casca danificada): 1.127 imagens
- `spotted` (manchado): 1.058 imagens

Para o treinamento, as imagens foram reorganizadas no formato de classificação do YOLO, com divisão de 85% para treino e 15% para validação.

## Modelo

Foi usado o **YOLO11n-cls**, a variante nano do YOLO11 para classificação de imagens. A escolha prioriza um modelo leve, adequado para inferência com menor custo computacional e para uma futura demo web.

## Resultado

Segundo a avaliação registrada no notebook:

- Top-1 Accuracy: **96,00%**
- Top-5 Accuracy: **100,00%**

## Uso

Instale as dependências:

```bash
pip install -r requirements.txt
```

Treine o modelo informando o dataset original:

```bash
python train.py --source caminho/para/soybean_dataset --save-dir modelos_salvos
```

Execute a inferência:

```bash
python predict.py --model modelos_salvos/best.pt --source caminho/para/imagem.jpg
```

O notebook permanece como espaço de exploração, EDA, avaliação e demonstração.