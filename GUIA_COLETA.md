# Guia de Coleta de Fotos — para fechar os ≥90% de recall com precisão estável

> ## 🎯 ALVO Nº1 (descoberto no mapa dos 12 defeitos, jun/2026): **V-strings COM disco faltando**
> O diagnóstico provou que a ÚNICA lacuna de dado é **cadeia em "V" com defeito**. Temos ~4406 V
> **saudáveis** e só **~5 V defeituosos** → o modelo não consegue ter precisão E recall ao mesmo
> tempo (FT1 alarma em todo V; ft3 não alarma em nenhum V). **Fotografe V-strings com disco
> faltando, de perto, vários ângulos.** Mire **30-50** exemplos de V defeituoso. Isso, mais que
> qualquer outra coisa, destrava o modelo. (Defeito em cadeia VERTICAL os dois modelos já pegam.)



> **Por que este guia existe.** Com as 44 fotos atuais (só **13 com defeito** → **12 recortes de
> disco-faltando**), o classificador *super-generaliza*: cada re-treino conserta um caso e quebra
> outro (augmentation → fine-tune #1 → fine-tune #2 mostraram o mesmo teto). A correção durável
> **não é mais ajuste de modelo — é mais dado real**. Este guia diz exatamente o que coletar.

---

## 1. Quanto coletar (metas escalonadas)

| Marco | Fotos COM defeito (disco faltando) | Cadeias SAUDÁVEIS variadas | Resultado esperado |
|---|---|---|---|
| **Hoje** | ~13 | ~17 | recall 85% / precisão 85% (instável) |
| **Marco 1 — estabilizar** | **+50** (total ~65) | **+50** | recall e precisão param de "trocar de erro" |
| **Marco 2 — generalizar** | **~150–200 frames únicos** | ~150 | desempenho confiável fora desta campanha |

> A auditoria do dataset aponta **>200 frames únicos por tipo de defeito** como o ponto onde o
> modelo generaliza de verdade. Não precisa chegar lá de uma vez — o **Marco 1 (+50 com defeito)**
> já deve estabilizar o que hoje oscila.

## 2. Como enquadrar — **o fator mais importante**

- ✅ **A cadeia de isoladores deve ocupar pelo menos ~20–30% da altura do quadro.** Aproxime até
  os **discos individuais ficarem nítidos**.
- ❌ **Evite as panorâmicas** (torre minúscula, <5% do quadro). Hoje **32% das fotos (14 de 44) são
  "indecidíveis"** justamente por isso — nem o olho humano julga, nem o modelo.
- 📐 Capture o **mesmo defeito de 2–3 ângulos/distâncias** (frontal e levemente oblíquo) — ajuda o
  modelo a reconhecer a falha de qualquer ponto de voo.

## 3. O que priorizar

1. **Disco faltando** (isolador de vidro) — é o defeito da rota supervisionada, **prioridade nº1**.
   Fotografe cadeias com disco(s) faltando, de perto.
2. **Cadeias saudáveis em variedade** (V e I, vários ângulos/luz) — **isto conserta os falsos
   alarmes**. Os erros DJI_0314/0318/0319 são cadeias saudáveis confundidas com defeito; o modelo
   precisa ver muitas saudáveis nesses enquadramentos.
3. **Secundários** (quando der): ferrugem (suspensões, yoke, vari-grip), ninho de pássaro (vari-grip).

## 4. Variar condições

As 44 atuais são **todas de dia ensolarado, mesma campanha**. Para o modelo não ficar "viciado"
nessa condição, colete também: **céu nublado, início de manhã / fim de tarde**, e idealmente
**torres/linhas diferentes**.

## 5. Reserve um conjunto de TESTE (honestidade das métricas)

Separe **~30–50 fotos (defeito + saudável) que NUNCA entrarão no treino** — só para medir. Hoje
medimos nas mesmas 44 que geram os recortes de treino, o que deixa os números **otimistas**. Um
conjunto reservado dá o número real de produção.

## 6. O fluxo (a ferramenta já existe)

1. **Coletar** as fotos seguindo os itens 2–4.
2. **Jogar a pasta** na aba **Análise** do app (processa todas).
3. **Revisar** na aba **Revisão** (você marca a verdade — leva minutos).
4. **Me avisar** — eu extraio os recortes, re-treino e rodo o **duplo-val** (val da base + as fotos
   reais) antes de promover. A base validada **nunca** é arriscada.

---

### Resumo de 1 linha
**Colete ~50 fotos próximas COM disco faltando + ~50 cadeias saudáveis variadas (e reserve ~40 só
para teste).** Isso estabiliza o que hoje oscila — e é o único caminho honesto para os ≥90%.
