from pyexpat.errors import messages

PROMPT_TEMPLATE = dict(

    deepseek_v4_flash_prompt_template ="""
    下面有一个或许与这个问题相关的参考段落，若你觉得参考段落能和问题相关，则先总结该参考段落内容。
    若你觉得参考段落和问题无关，则使用你自己的原始知识来回答用户问题，并且总是使用中文来回答
    问题：{question}
    可参考的上下文：
    ...
    {context}
    有用的回答
    """
)



class BaseModel:
    """
    基础模型类，作为所有模型的基类
    包含一些通用的接口，如加载模型、生成回答等
    """
    def __init__(self, path:str='')->None:
        self.path = path

    def chat(self, prompt:str, history:List[dict],content:str)->str:
        """
        使用模型生成回答的抽象方法
        :param prompt: 用户的提问内容
        :param history: 之前的对话历史
        :param content: 提供的上下文内容
        :return: 模型生成的答案
        """
        pass
    def load_mode(self):
        """
        记载模型的方法，通常用于本地模型
        :return:
        """
        pass

class DEEPSEEKV4Flash(BaseModel):
    """
    DEEPSEEKV4Flash
    """
    def __init__(self, api_key:str, base_url:str="https://api.deepseek.com")->None:
        super().__init__()
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, prompt:str, history:List=[],content:str='')->str:
        """
        使用DEEPSEEKV4Flash 生成回答
        :param prompt: 用户的提示词
        :param history:之前的历史回答
        :param content: 可参考的上下文信息
        :return:生成回答
        """
        # 构建包含问题 和上下文的完整提示词
        full_prompt = PROMPT_TEMPLATE["deepseek_v4_flash_prompt_template"].format(question=prompt,context=content)
        response = self.client.chat.completions.create(
            model = 'deepseek_v4_flash',
            messages = [{"role":"user", "content":full_prompt}]
        )
        # 返回模型生成的第一个回答
        return response.choices[0].message.content
